"""Single-GPU LoRA study with resumable, versioned virtual-time jobs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
from statistics import mean
from time import perf_counter
import zipfile

import torch

from .adapter import adapt, adapter_state, load_adapter
from .policy import LanguagePolicy, TinyPolicy
from .schedule import synthetic, virtual
from .task import logp, objective, predictions, rollout, scores_from, states
from .train import Config, write_json

BASE_FILES = ("__init__", "policy", "adapter", "schedule", "task", "engine", "train", "scale")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def conditions(study):
    """Map distinct experimental arms to actual schedule and objective settings."""
    def arm(mode, slow, workers=6, fixed_order=False, corrected=True):
        return dict(mode=mode, slow=slow, workers=workers, fixed_order=fixed_order,
                    corrected=corrected)

    arms = {}
    for lane in "AB":
        arms[f"cutoff-{lane}"] = arm("cutoff", lane)
        arms[f"keep-{lane}"] = arm("keep", lane)
        arms[f"ordered-{lane}"] = arm("ordered", lane, 4)
        if study == "ablation":
            arms[f"cutoff4-{lane}"] = arm("cutoff", lane, 4)
            arms[f"sync-{lane}"] = arm("sync", lane, 1)
            arms[f"uncorrected-{lane}"] = arm("keep", lane, corrected=False)
    if study == "ablation":
        arms["equal-random"] = arm("cutoff", "equal")
        arms["equal-fixed"] = arm("cutoff", "equal", fixed_order=True)
    return arms


def names(args):
    for seed in args.seeds:
        for label, params in conditions(args.study).items():
            yield f"{label}-{seed}", dict(seed=seed, **params)


def resolve(args):
    """Soft duration, output directory and checkpoint interval are not science."""
    path = args.out / "plan.json"
    prior = read(path) if path.exists() else None
    source = {f: digest(Path(__file__).with_name(f + ".py")) for f in BASE_FILES}
    if args.stage == "report":
        if not prior:
            raise ValueError("No plan to report")
        dtype = prior["dtype"] if args.dtype == "auto" else args.dtype
        assets = prior["assets"]
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("No CUDA GPU. Select a GPU runtime.")
        bf16 = (args.device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
                and torch.cuda.is_bf16_supported())
        dtype = ("bf16" if bf16 else "fp32") if args.dtype == "auto" else args.dtype
        if dtype == "bf16" and not bf16:
            raise ValueError("Select auto or fp32 for this GPU")
        assets = {}
        if args.model != "tiny":
            root = Path(args.model)
            if not (root / "config.json").is_file() or not list(root.glob("*.safetensors")):
                raise ValueError("Expected a local safetensors snapshot")
            assets = {p.name: digest(p) for p in sorted(root.iterdir())
                      if p.suffix in {".safetensors", ".json", ".txt", ".model"} and p.is_file()}
        elif args.model_id != "tiny":
            raise ValueError("Tiny policy needs --model-id tiny")
    plan = {k: vars(args)[k] for k in ("model_id", "revision", "steps", "seeds", "groups",
                                      "size", "rank", "lr", "eval_tickets")}
    plan.update(source=source, assets=assets, dtype=dtype, study=args.study,
                arms=conditions(args.study), cap=3,
                clip=0.2, train_tickets=[0, 191], first_eval_ticket=192)
    if prior and prior != plan:
        changed = sorted(k for k in set(prior) | set(plan) if prior.get(k) != plan.get(k))
        raise ValueError(f"Study identity mismatch {changed}. Use a different run folder.")
    if not prior:
        if any(args.out.iterdir()):
            raise ValueError("Nonempty study without a committed plan. Use a fresh folder.")
        write_json(path, plan)
    key = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    print(f"Study {key} | {args.model_id} {dtype} | {args.out}", flush=True)
    return key, dtype


def restore(folder, key):
    """Read the newest verified slot. A partial write leaves its peer intact."""
    records = []
    for path in folder.glob("slot-*.json"):
        try:
            info = read(path)
            if info["key"] != key:
                raise ValueError("Incompatible checkpoint")
            target = path.with_suffix(".pt")
            if info["sha256"] == digest(target):
                records.append((info["step"], target))
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            continue
    if not records:
        if list(folder.glob("slot-*.json")):
            raise ValueError(f"No valid checkpoint in {folder}")
        return None
    step, path = max(records)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["key"] != key or state["step"] != step:
        raise ValueError("Checkpoint payload disagrees with its marker")
    return state


def save(folder, state):
    slot = state["generation"] % 2
    target = folder / f"slot-{slot}.pt"
    tmp = target.with_suffix(".partial")
    torch.save(state, tmp)
    sha = digest(tmp)
    tmp.replace(target)
    if digest(target) != sha:
        raise OSError(f"Failed readback at {target}")
    write_json(target.with_suffix(".json"),
               {"key": state["key"], "step": state["step"], "sha256": sha})


def checked(folder, key, steps, params):
    path = folder / "summary.json"
    if not path.exists():
        return None
    result = read(path)
    if (result["key"] != key or result["step"] != steps
            or any(result.get(k) != v for k, v in params.items())
            or sum(result["admitted"].values()) != steps
            or digest(folder / "predictions.json") != result["prediction_sha256"]
            or digest(folder / "history.json") != result["history_sha256"]):
        raise ValueError(f"Inconsistent results at {folder}")
    return result


def sync(args):
    if args.device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def current_logps(model, batch):
    """Score the *sampled* actions in the same shape as the learner forward."""
    lane, ticket, observed, first, second = batch[:, :5].long().T
    inputs = torch.cat([states(lane, ticket), states(lane, ticket, first, observed)])
    return logp(model(inputs), torch.cat([first, second])).reshape(2, -1).T


def projected_jobs(seed, arm, steps):
    """Replay the output-independent clock, including drops and jobs still in flight."""
    jobs = synthetic(seed, arm["slow"], 0, arm["fixed_order"])
    launched = 0

    def count(job, version):
        nonlocal launched
        launched += 1

    for event, take, _ in virtual(jobs, arm["mode"], arm["workers"], 3, 1, count):
        if take and event.step + 1 == steps:
            return launched


def estimate(args, times, overhead):
    """Project the complete matrix from the four-step pilot, in serial minutes.

    The two scenarios use the mean and maximum observed operation times after
    warm-up. Actual runtime can exceed either estimate.
    """
    samples = {name: values[1:] or values or [0] for name, values in times.items()}
    seeds = len(args.seeds)
    updates = seeds * args.steps
    saves = seeds * math.ceil(args.steps / args.checkpoint_every)
    arms = {}
    for label, arm in conditions(args.study).items():
        jobs = sum(projected_jobs(s, arm, args.steps) for s in args.seeds)
        active, serial = [], []
        for statistic in (mean, max):
            cost = {name: statistic(values) for name, values in samples.items()}
            work = jobs * cost["sampling"] + updates * cost["learning"]
            if not arm["corrected"]:
                work += updates * cost["rescoring"]
            active.append(work / 60)
            serial.append((work + seeds * overhead + saves * cost["checkpoint"]) / 60)
        arms[label] = dict(jobs=jobs, active_minutes=active, serial_minutes=serial)

    def total(field):
        return [sum(row[field][i] for row in arms.values()) for i in (0, 1)]

    return dict(study=args.study, arms_per_seed=len(arms), training_runs=seeds * len(arms),
                optimizer_steps=updates * len(arms), checkpoint_every=args.checkpoint_every,
                projection_by_arm=arms, estimated_active_minutes=total("active_minutes"),
                estimated_serial_minutes=total("serial_minutes"))


def advise(args, pilot):
    # Checkpoint frequency can change between sessions without changing training.
    if args.checkpoint_every != pilot["checkpoint_every"]:
        pilot = {**pilot, **estimate(args, pilot["seconds_by_operation"], pilot["overhead_s"])}
    mean_min, slow_min = pilot["estimated_serial_minutes"]
    print(f"{args.study} | {pilot['training_runs']} runs | {pilot['optimizer_steps']} updates | "
          f"full-study estimate {mean_min:.2f} min (mean), {slow_min:.2f} min (slow scenario)")
    if args.budget_hours is not None and slow_min > 60 * args.budget_hours:
        print(f"WARNING • Full-study estimate exceeds the {args.budget_hours:g} h advisory budget. "
              "Training settings are unchanged.", flush=True)
    return pilot


def execute(args, key, dtype, folder, params, deadline, pilot=False, *, prepared_model=None):
    """No dropout or stochastic kernels are requested. Sampling is keyed by job ID."""
    started = perf_counter()
    config = params.copy()
    corrected = config.pop("corrected")
    cfg = Config(**config, steps=4 if pilot else args.steps, groups=args.groups, size=args.size,
                 eval_tickets=args.eval_tickets, lr=args.lr, device=args.device)
    cfg.validate(1)
    folder.mkdir(parents=True, exist_ok=True)
    old = None if pilot else restore(folder, key)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(cfg.seed)
    precision = torch.bfloat16 if dtype == "bf16" else torch.float32
    if prepared_model is None:
        base = TinyPolicy() if args.model == "tiny" else LanguagePolicy(args.model, dtype=precision)
        model = adapt(base.to(args.device, dtype=precision), args.rank).eval()
    else:
        # A large frozen model can be shared across serial arms. The caller
        # initializes fresh adapters per seed before any checkpoint restore.
        model = prepared_model().eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.01)
    if old:
        load_adapter(model, old["adapter"])
        optimizer.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(old["cuda_rng"])
    resume = old["step"] if old else 0
    pending = old["pending"] if old else {}
    history = old["history"] if old else []
    generation = old["generation"] if old else 0
    initial = old["initial"] if old else predictions(model, cfg.eval_tickets).tolist()
    sync(args)
    print(f"{folder.name} step {resume}/{cfg.steps}, {len(pending)} in flight", flush=True)
    prepared = perf_counter()
    times = {"sampling": [], "learning": [], "checkpoint": [], "rescoring": []}
    jobs = synthetic(cfg.seed, cfg.slow, cfg.groups * cfg.size * 2, cfg.fixed_order)

    def dispatch(job, version):
        # Replay the deterministic clock up to the checkpoint, without recomputing
        # old-policy actions. The saved pending tensors hold those exact actions.
        if version >= resume:
            t = perf_counter()
            pending[job.id] = rollout(model, job, cfg)
            sync(args)
            times["sampling"].append(perf_counter() - t)

    clock = virtual(jobs, cfg.mode, cfg.workers, cfg.cap, 1, dispatch)
    if resume < cfg.steps:
        for event, take, _ in clock:
            if event.step < resume:
                continue
            data = pending.pop(event.job.id)
            row = dict(id=event.job.id, lane=event.job.lane, lag=event.lag, step=event.step,
                       accepted=take, pulled=event.pulled, reward=data[:, 7].mean().item())
            history.append(row)
            if not take:
                continue
            t = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            batch = data.to(args.device)
            if not corrected or (pilot and args.study == "ablation"):
                sync(args)
                rescore_start = perf_counter()
                current = current_logps(model, batch)
                if not corrected:
                    # With dropout disabled the forward ratio is one, but its
                    # gradient is the unweighted score of the sampled action.
                    batch[:, 5:7] = current
                sync(args)
                extra = perf_counter() - rescore_start
                times["rescoring"].append(extra)
                t += extra
            loss, ratio, ties = objective(model, batch, cfg.size, cfg.clip, 0, 1, False)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
            optimizer.step()
            sync(args)
            times["learning"].append(perf_counter() - t)
            step = event.step + 1
            row.update(grad_norm=norm.item(), tied=ties.item(), ratio_max=ratio.max().item(),
                       ratio_outside=((ratio < .8) | (ratio > 1.2)).float().mean().item())
            pause = not pilot and perf_counter() >= deadline and step < cfg.steps
            if step == cfg.steps or step % args.checkpoint_every == 0 or pause:
                t = perf_counter()
                generation += 1
                save(folder, dict(key=key, generation=generation, step=step, history=history,
                                  pending=pending, initial=initial, adapter=adapter_state(model),
                                  optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None))
                times["checkpoint"].append(perf_counter() - t)
                print(f"{folder.name} saved {step}/{cfg.steps}", flush=True)
                if pause:
                    return None
            if step == cfg.steps:
                break
    t = perf_counter()
    final = predictions(model, cfg.eval_tickets)
    write_json(folder / "predictions.json", dict(columns=["lane", "ticket", "bit", "p_tool", "p_reply"],
                                                 before=initial, after=final.tolist()))
    write_json(folder / "history.json", history)
    accepted = [r for r in history if r["accepted"]]
    if len(accepted) != cfg.steps:
        raise ValueError("Missing optimizer steps")
    environment = dict(python=platform.python_version(), torch=str(torch.__version__),
                       device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                       cuda=torch.version.cuda, dtype=dtype)
    if prepared_model is None and args.model != "tiny":
        import transformers
        environment["transformers"] = transformers.__version__
    result = dict(key=key, step=cfg.steps, **params, initial=scores_from(torch.tensor(initial)),
                  final=scores_from(final), environment=environment,
                  admitted={lane: sum(r["lane"] == lane for r in accepted) for lane in "AB"},
                  dropped=len(history) - len(accepted), pending=len(pending),
                  virtual_ticks=accepted[-1]["pulled"] + 1, lag_max=max(r["lag"] for r in accepted),
                  ratio_outside=mean(r["ratio_outside"] for r in accepted),
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in trainable),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                  history_sha256=digest(folder / "history.json"),
                  prediction_sha256=digest(folder / "predictions.json"))
    if prepared_model is not None:
        result["elapsed_s"] = perf_counter() - started
        result["tied_fraction"] = mean(r["tied"] for r in accepted)
        result["generated_actions"] = 2 * (len(history) + len(pending)) * cfg.groups * cfg.size
        result["parameters"] = sum(
            math.prod(p.quant_state.shape) if getattr(p, "quant_state", None) is not None
            else p.numel() for p in model.parameters())
        if hasattr(model, "source_parameters"):
            result["source_parameters"] = model.source_parameters
            result["parameters"] = model.source_parameters + result["trainable"]
        if hasattr(model, "packed_expert_parameters"):
            result["packed_expert_parameters"] = model.packed_expert_parameters
        result["peak_reserved_bytes"] = (torch.cuda.max_memory_reserved()
                                         if args.device == "cuda" else None)
    if pilot:
        overhead = prepared - started + perf_counter() - t
        result.update(seconds_by_operation=times, overhead_s=overhead,
                      **estimate(args, times, overhead))
    write_json(folder / "summary.json", result)
    return result


def contrast(deltas):
    """Resample whole paired seeds. With five seeds this is descriptive only."""
    rng = random.Random(17)
    draws = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(10000))
    return dict(by_seed=deltas, mean=mean(deltas), low=min(deltas), high=max(deltas),
                bootstrap95=[draws[249], draws[9749]], bootstrap_seed=17, resamples=10000)


def compare(args, runs):
    """Pair by seed within delay direction, then average both directions per seed."""
    arms, paired = {}, {}
    for label, params in conditions(args.study).items():
        lane = params["slow"]
        baseline = "equal-random" if lane == "equal" else f"cutoff-{lane}"
        control = baseline if params["corrected"] else f"keep-{lane}"
        values = [runs[f"{label}-{s}"] for s in args.seeds]

        def differences(reference):
            return [r["final"]["balanced"] - runs[f"{reference}-{r['seed']}"]["final"]["balanced"]
                    for r in values]

        arms[label] = dict(
            mean_balanced=mean(r["final"]["balanced"] for r in values),
            mean_weaker=mean(r["final"]["weaker"] for r in values),
            mean_A=mean(r["final"]["A"] for r in values),
            mean_B=mean(r["final"]["B"] for r in values),
            share_A=mean(r["admitted"]["A"] / args.steps for r in values),
            slow_share=None if lane == "equal" else mean(r["admitted"][lane] / args.steps for r in values),
            mean_discarded=mean(r["dropped"] for r in values),
            mean_virtual_ticks=mean(r["virtual_ticks"] for r in values),
            mean_ratio_outside=mean(r["ratio_outside"] for r in values),
            control=control, paired_delta_vs_control=differences(control),
            paired_delta_vs_cutoff=differences(baseline))
        if lane != "equal" and args.study == "ablation":
            arms[label]["paired_delta_vs_sync"] = differences(f"sync-{lane}")

    for label in arms:
        if label.endswith("-B"):
            continue
        swapped = label.endswith("-A")
        method = label[:-2] if swapped else label
        labels = [f"{method}-A", f"{method}-B"] if swapped else [label]
        diffs = [mean(pair) for pair in zip(*(arms[k]["paired_delta_vs_control"] for k in labels))]
        paired[method] = dict(controls=[arms[k]["control"] for k in labels],
                              balanced_delta_by_seed=diffs, mean_balanced_delta=mean(diffs))
        if swapped:
            for lane, other in (("A", "B"), ("B", "A")):
                paired[method][f"{lane}_fast_minus_slow"] = [
                    runs[f"{method}-{other}-{s}"]["final"][lane]
                    - runs[f"{method}-{lane}-{s}"]["final"][lane] for s in args.seeds]
            costs = [(a + b) / 2 for a, b in zip(paired[method]["A_fast_minus_slow"],
                                               paired[method]["B_fast_minus_slow"])]
            paired[method]["delay_penalty"] = contrast(costs)
    diff = [x - y for x, y in zip(paired["cutoff"]["delay_penalty"]["by_seed"],
                                  paired["ordered"]["delay_penalty"]["by_seed"])]
    return dict(study=args.study, seeds=args.seeds, arms=arms, paired=paired,
                cutoff_minus_ordered_penalty=contrast(diff))


def report(args, key, *, attachments=()):
    if read(args.out / "pilot.json")["key"] != key + "/pilot":
        raise ValueError("Pilot identity mismatch")
    runs, files = {}, ["plan.json", "pilot.json", *attachments]
    for name, params in names(args):
        folder = args.out / name
        row = checked(folder, key + "/" + name, args.steps, params)
        if row is None:
            raise ValueError(f"Incomplete study. Missing {name}")
        predictions_file = read(folder / "predictions.json")
        rows = torch.tensor(predictions_file["after"])
        expected = torch.cartesian_prod(torch.arange(2), torch.arange(192, 192 + args.eval_tickets),
                                        torch.arange(2))
        if (not torch.equal(rows[:, :3], expected) or not torch.isfinite(rows).all()
                or not ((rows[:, 3:] >= 0) & (rows[:, 3:] <= 1)).all()
                or scores_from(rows) != row["final"]):
            raise ValueError(f"Bad predictions for {name}")
        runs[name] = row
        files.extend(f"{name}/{f}.json" for f in ("summary", "history", "predictions"))
    comparison = compare(args, runs)
    write_json(args.out / "comparison.json", dict(key=key, **comparison))
    tmp = args.out / "evidence.partial"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files + ["comparison.json"]:
            bundle.write(args.out / path, path)
    with zipfile.ZipFile(tmp) as bundle:
        if bundle.testzip() is not None:
            raise OSError("Evidence ZIP failed validation")
    target = args.out / "evidence.zip"
    tmp.replace(target)
    print(json.dumps(comparison["paired"], indent=2))
    print("Cutoff minus ordered delay penalty", comparison["cutoff_minus_ordered_penalty"])
    print("EVIDENCE_READY", target, target.stat().st_size, "bytes")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", required=True, choices=["pilot", "train", "report"])
    p.add_argument("--study", choices=["primary", "ablation"], default="primary")
    p.add_argument("--budget-hours", type=float, help="Advisory total study budget in hours")
    p.add_argument("--model", default="tiny")
    p.add_argument("--model-id", default="tiny")
    p.add_argument("--revision", default="builtin")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 12, 13])
    for k, default in dict(groups=2, size=4, rank=8, eval_tickets=16,
                           checkpoint_every=10, steps=150).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=default)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--minutes", type=float, default=90)
    args = p.parse_args(argv)
    deadline = perf_counter() + args.minutes * 60
    if args.budget_hours is not None and not 0 < args.budget_hours < math.inf:
        p.error("Use a positive finite advisory budget")
    if (min(args.rank, args.checkpoint_every, args.steps) < 1 or not 0 <= args.minutes < math.inf
            or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0):
        p.error("Use unique nonnegative seeds, positive rank and steps, and nonnegative minutes.")
    Config(groups=args.groups, size=args.size, eval_tickets=args.eval_tickets, lr=args.lr).validate(1)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    key, dtype = resolve(args)
    if args.stage == "report":
        return report(args, key)
    pilot = args.out / "pilot.json"
    if args.stage == "pilot":
        if pilot.exists():
            result = read(pilot)
            if result["key"] != key + "/pilot":
                raise ValueError("Pilot identity mismatch")
        else:
            result = execute(args, key + "/pilot", dtype, args.out / "pilot",
                             dict(seed=7, **conditions(args.study)["cutoff-B"]), deadline, pilot=True)
        updated = advise(args, result)
        if not pilot.exists() or updated != result:
            write_json(pilot, updated)
        result = updated
        print(json.dumps(result, indent=2))
        print("PILOT_READY", pilot)
        return
    if not pilot.exists() or read(pilot)["key"] != key + "/pilot":
        raise ValueError("Run the matching pilot first")
    advise(args, read(pilot))
    for name, params in names(args):
        folder = args.out / name
        arm = key + "/" + name
        if checked(folder, arm, args.steps, params):
            print(f"Reused {name}", flush=True)
            continue
        if perf_counter() >= deadline or not execute(args, arm, dtype, folder, params, deadline):
            print("PAUSED", args.out, "resume with the same scientific settings")
            return
    print("TRAINING_COMPLETE", args.out)


if __name__ == "__main__":
    main()
