"""Pilot all four L4 models, then freeze a shared, cost-only update horizon."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile
from time import perf_counter

import torch

from laglens import scale
from laglens.adapter import LoRALinear
from laglens.train import write_json
from . import study

BOOKS = {"4B": "01_Qwen_4B", "9B": "02_Qwen_9B", "20B": "03_GPT_OSS_20B", "35B": "04_Qwen_35B"}
HORIZONS = (48, 32, 24, 16, 12, 8)
LIMIT_S = 180 * 60
RESERVE_S = 180
PROTOCOL = "laglens-4.0-qlora"


def key_of(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def verify_gradient(model, args):
    """Independent numerical fixture. Never used as reward, training data or evidence."""
    device = args.device
    x = torch.tensor([[0, 0, 0, 2, 2], [1, 0, 0, 2, 2],
                      [0, 0, 1, 0, 0], [1, 0, 1, 1, 1],
                      [1, 1, 1, 1, 0], [0, 1, 1, 1, 1]], device=device)
    layers = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    if not layers:
        raise ValueError("Missing attention adapters")
    if not args.smoke and (any(n.split(".")[-1] not in {"q_proj", "v_proj"} for n in layers)
                           or sum(n.endswith("q_proj") for n in layers) * 2 != len(layers)):
        raise ValueError("Expected paired query/value adapters only")
    expected = {"4B":16, "9B":16, "20B":48, "35B":20}
    if not args.smoke and len(layers) != expected[args.model]:
        raise ValueError(f"Wrong attention target count for {args.model}")
    parameters = [p for p in model.parameters() if p.requires_grad]
    if {id(p) for p in parameters} != {id(p) for m in layers.values() for p in (m.A, m.B)}:
        raise ValueError("Unexpected trainable parameters")
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
    logits = model(x).float()
    if logits.shape != (len(x), 2) or not torch.isfinite(logits).all():
        raise ValueError("Nonfinite or missing A/B logits")
    # Probe a logit margin because the actual pilot may have all-tied reward groups.
    (logits[:, 0] - logits[:, 1]).mean().backward()
    if any(p.grad is None for p in parameters):
        raise ValueError("An adapter was detached from the objective")
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step()
    changed = [n for n, layer in layers.items() if bool(layer.B.detach().ne(0).any())]
    if not changed or not all(torch.isfinite(p).all() for p in parameters):
        raise ValueError("No finite adapter update on the gradient fixture")
    optimizer.zero_grad(set_to_none=True)
    print("GRADIENT_READY", len(changed), "/", len(layers), "projections moved", flush=True)
    return dict(grad_norm=float(norm), projections=list(layers), changed=changed,
                trainable=sum(p.numel() for p in parameters))


def load_checked(args, dtype):
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    factory = study.qlora_factory(args, dtype)
    torch.manual_seed(701)
    check = verify_gradient(factory(), args)
    # The factory resets ALL adapter matrices before both pilot and training.
    scale.sync(args)
    memory = {}
    if args.device == "cuda":
        free, total = torch.cuda.mem_get_info()
        memory = dict(load_and_step_allocated=torch.cuda.max_memory_allocated(),
                      load_and_step_reserved=torch.cuda.max_memory_reserved(),
                      total=total, free_after_step=free)
    return factory, dict(probe=check, memory_bytes=memory, prepare_seconds=perf_counter()-start)


def estimate_rows(args, result, spent, reload_s):
    """The candidate table depends only on measured costs and the protocol."""
    candidates = {}
    for count in ((args.steps,) if args.smoke else HORIZONS):
        candidate = argparse.Namespace(**{**vars(args), "steps": count})
        budget = scale.estimate(candidate, result["seconds_by_operation"], result["overhead_s"])
        mean_m, slow_m = budget["estimated_serial_minutes"]
        projected = spent + reload_s + 60 * slow_m
        candidates[str(count)] = dict(mean_minutes=mean_m, slow_minutes=slow_m,
                                      total_seconds=projected)
    return candidates


def pilot(args, key, dtype, start, deadline):
    folder = args.out
    path = folder / "pilot.json"
    if path.exists():
        result = scale.read(path)
        if result["key"] != key + "/pilot":
            raise ValueError("Incompatible pilot")
    else:
        factory, audit = load_checked(args, dtype)
        if perf_counter() >= deadline:
            print("PAUSED • model loading used this session")
            return
        result = scale.execute(args, key + "/pilot", dtype, folder/"pilot",
                               dict(seed=7, **scale.conditions(args.study)["cutoff-B"]),
                               deadline, pilot=True, prepared_model=factory)
        if args.device == "cuda":
            audit["memory_bytes"].update(pilot_reserved=torch.cuda.max_memory_reserved(),
                                         pilot_allocated=torch.cuda.max_memory_allocated())
        # A second cold setup is allowed for each training VM. Neither the final
        # rewards nor the pilot improvement enter the feasibility decision.
        spent = args.spent + perf_counter() - start
        reload_s = args.setup + audit["prepare_seconds"]
        result.update(**audit, elapsed_through_pilot_s=spent, reload_allowance_s=reload_s,
                      candidates=estimate_rows(args, result, spent, reload_s))
        write_json(path, result)
    print("Peak bytes", result["memory_bytes"], "| trainable", result["probe"]["trainable"])
    print("Pilot mean tied fraction", result["tied_fraction"], "| initial", result["initial"])
    for steps, row in result["candidates"].items():
        print(steps, "steps per arm • projected total", round(row["total_seconds"]/60, 1), "min")
    print("PILOT_READY", path, flush=True)


def read_matrix(args):
    """Require the same protocol, seeds, source, runtime and horizon at every size."""
    root = args.root
    current = scale.read(args.out / "plan.json")
    members = {}
    missing = []
    for model, name in BOOKS.items():
        folder = root / name / args.run
        if not (folder / "pilot.json").exists():
            missing.append(name)
            continue
        plan, measured = scale.read(folder/"plan.json"), scale.read(folder/"pilot.json")
        expected = argparse.Namespace(**{**vars(args), "model": model})
        required = {**current, "checkpoint": study.specification(expected), "model": model}
        if plan != required or measured["key"] != key_of(plan) + "/pilot":
            raise ValueError(f"Mismatched pilot for {model}. Check model, source, GPU and versions.")
        if not measured["probe"]["changed"] or measured["step"] != 4:
            raise ValueError(f"Incomplete QLoRA pilot for {model}")
        costs = estimate_rows(args, measured, measured["elapsed_through_pilot_s"],
                              measured["reload_allowance_s"])
        if costs != measured["candidates"]:
            raise ValueError(f"Changed projection for {model}")
        members[model] = dict(plan=key_of(plan), pilot_sha256=scale.digest(folder/"pilot.json"),
                              projection=costs)
    if missing:
        print("PILOTS_PENDING", ", ".join(missing))
        return
    for count in ((args.steps,) if args.smoke else HORIZONS):
        if all(row["projection"][str(count)]["total_seconds"] <= LIMIT_S - RESERVE_S
               for row in members.values()):
            return dict(protocol=PROTOCOL, steps=count, members=members)
    print("BUDGET_PAUSED • even the minimum matched horizon exceeds a notebook allocation.")


def training(args, dtype, deadline):
    matrix = read_matrix(args)
    if not matrix:
        return
    measured = scale.read(args.out / "pilot.json")
    base = scale.read(args.out / "plan.json")
    args.out = args.out / "study"
    args.steps = matrix["steps"]
    args.out.mkdir(exist_ok=True)
    plan = {**base, "steps": args.steps, "matrix": matrix}
    key = key_of(plan)
    path = args.out/"plan.json"
    if path.exists() and scale.read(path) != plan:
        raise ValueError("Shared horizon or peer pilot changed. Refusing to mix runs.")
    if not path.exists():
        write_json(path, plan)
    paired = {**measured, "measured_pilot_key": measured["key"], "key": key + "/pilot",
              **scale.estimate(args, measured["seconds_by_operation"], measured["overhead_s"])}
    pilot_path = args.out/"pilot.json"
    if pilot_path.exists() and scale.read(pilot_path) != paired:
        raise ValueError("Changed pilot record")
    if not pilot_path.exists():
        write_json(pilot_path, paired)
    print("MATCHED_PLAN", key_of(matrix), "| common updates per arm", args.steps, flush=True)
    remaining = [(name, params) for name, params in scale.names(args)
                 if not scale.checked(args.out/name, key+"/"+name, args.steps, params)]
    if remaining:
        factory, audit = load_checked(args, dtype)
        if audit["probe"]["trainable"] != measured["probe"]["trainable"]:
            raise ValueError("Unexpected change in trainable parameter count")
        if perf_counter() >= deadline:
            print("PAUSED • setup used this session")
            return
        for name, params in remaining:
            folder = args.out / name
            if perf_counter() >= deadline or not scale.execute(
                    args, key+"/"+name, dtype, folder, params, deadline, prepared_model=factory):
                print("PAUSED", folder, "• keep the same run name and settings")
                return
    print("TRAINING_COMPLETE", args.out)


def collect(root, run):
    """Publish only complete, comparable results. Keep the individual archives."""
    archives = {m: root / book / run / "study" / "evidence.zip" for m, book in BOOKS.items()}
    missing = [m for m, path in archives.items() if not path.is_file()]
    if missing:
        print("Other reports pending", missing)
        return
    matrix, rows = None, {}
    for model, path in archives.items():
        with zipfile.ZipFile(path) as bundle:
            if bundle.testzip():
                raise ValueError(f"Archive failed CRC for {model}")
            plan, report, pilot = (json.loads(bundle.read(name+".json"))
                                   for name in ("plan", "comparison", "pilot"))
        if matrix is None:
            matrix = plan["matrix"]
        if (matrix != plan["matrix"] or plan["protocol"] != PROTOCOL or plan["kind"] != "qlora"
                or plan["model"] != model or report["key"] != key_of(plan)
                or plan["steps"] != matrix["steps"] or report["seeds"] != plan["seeds"]
                or pilot["key"] != report["key"] + "/pilot"
                or set(report["arms"]) != set(scale.conditions("ablation"))):
            raise ValueError(f"Unmatched evidence at {model}")
        contrast = report["cutoff_minus_ordered_penalty"]
        if len(contrast["by_seed"]) != len(plan["seeds"]):
            raise ValueError(f"Incomplete paired estimates at {model}")
        rows[model] = dict(model=plan["checkpoint"]["repo"], seeds=plan["seeds"],
                           trainable=pilot["probe"]["trainable"], steps=plan["steps"],
                           sha256=scale.digest(path), delay_penalty_reduction=contrast)
    target = root / ("comparison-" + run + ".json")
    write_json(target, dict(matrix=matrix, models=rows, synthetic=plan["smoke"]))
    print("COMPARISON_READY", target)


def report(args):
    parent = scale.read(args.out/"plan.json")
    args.out = args.out/"study"
    plan = scale.read(args.out/"plan.json")
    args.steps = plan["steps"]
    matrix = plan["matrix"]
    if (plan != {**parent, "steps": matrix["steps"], "matrix": matrix}
            or set(matrix["members"]) != set(BOOKS)
            or matrix["members"][args.model]["plan"] != key_of(parent)):
        raise ValueError("Inconsistent comparison matrix")
    study.study_report(args, key_of(plan))
    collect(args.root, args.run)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(BOOKS), required=True)
    p.add_argument("--stage", choices=["pilot", "train", "report"], required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--minutes", type=float, default=170.)
    p.add_argument("--spent", type=float, default=0.)
    p.add_argument("--setup", type=float, default=0.)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run):
        p.error("Invalid run name")
    if (not 0 < args.minutes <= 180 or not 0 <= args.spent < LIMIT_S
            or not 0 <= args.setup < LIMIT_S):
        p.error("Invalid allocation")
    args.kind, args.cache_only, args.protocol = "qlora", False, PROTOCOL
    args.device = "cpu" if args.smoke else "cuda"
    args.rank, args.groups, args.size, args.lr = 8, 2, 4, .0001
    args.steps, args.seeds = (4, [11]) if args.smoke else (HORIZONS[0], [11, 12, 13])
    args.checkpoint_every = 2 if args.smoke else 10
    args.study, args.budget_hours, args.eval_tickets = "ablation", 3, 16
    args.out = args.root / BOOKS[args.model] / args.run
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1 if args.smoke else 2)
    start = perf_counter()
    deadline = start + min(args.minutes*60, LIMIT_S - args.spent - RESERVE_S)
    if args.stage != "report" and deadline <= start:
        print("BUDGET_PAUSED • no time available")
        return
    if not args.smoke and args.stage != "report":
        if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name().split():
            raise ValueError("Choose an NVIDIA L4 for this matched comparison")
    key, dtype = study.identity(args)
    if args.stage == "report":
        return report(args)
    if args.stage == "pilot":
        return pilot(args, key, dtype, start, deadline)
    training(args, dtype, deadline)


if __name__ == "__main__":
    main()
