"""Run one of the scale studies. Use a dedicated output folder per plan."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from laglens import scale
from laglens.adapter import LoRALinear, adapt
from laglens.policy import TinyPolicy
from laglens.train import Config, write_json
from . import features


def specification(args):
    if args.smoke:
        return {"repo": "synthetic", "revision": "offline"}
    if args.kind == "qlora":
        from .moe_assets import MOE
        from .qlora import QLORA
        return {**QLORA, **MOE}[args.model]
    from .gguf import GGUF
    return GGUF[args.model]


def identity(args):
    root = Path(__file__).resolve().parents[1]
    paths = [root / "laglens" / (f + ".py") for f in scale.BASE_FILES]
    paths.extend(sorted((root / "large").glob("*.py")))
    plan = dict(source={p.relative_to(root).as_posix(): scale.digest(p) for p in paths},
                checkpoint=specification(args), model=args.model, kind=args.kind,
                smoke=args.smoke, steps=args.steps, seeds=args.seeds, lr=args.lr,
                rank=args.rank, groups=args.groups, size=args.size, arms=scale.conditions(args.study),
                cap=3, clip=.2, first_eval_ticket=192, eval_tickets=args.eval_tickets,
                train_tickets=[0, 191], probe_logits=features.WIDTH if args.kind == "head" else None)
    if getattr(args, "protocol", None):
        plan["protocol"] = args.protocol
    path = args.out / "plan.json"
    prior = scale.read(path) if path.exists() else None
    if args.stage == "report" or args.cache_only:
        if not prior:
            raise ValueError("No saved plan available")
        runtime = prior["runtime"]
    elif args.smoke:
        runtime = {"gpu": "none", "dtype": "fp32", "torch": str(torch.__version__)}
    else:
        import subprocess
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap",
                                       "--format=csv,noheader"], text=True).splitlines()[0]
        dtype = "fp32"
        if args.kind == "qlora":
            if not torch.cuda.is_available():
                raise ValueError("Select a GPU runtime for QLoRA")
            native = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
            if args.model in ("20B", "35B") and not native:
                raise ValueError("Use an L4 with native BF16 for 20B and 35B")
            dtype = "bf16" if native else "fp16"
        packages = ["torch", "numpy", "huggingface-hub"]
        packages += (["transformers", "bitsandbytes", "accelerate", "safetensors", "tokenizers"]
                     if args.kind == "qlora" else ["llama-cpp-python"])
        runtime = dict(gpu=gpu, dtype=dtype, cuda=torch.version.cuda,
                       versions={p: importlib.metadata.version(p) for p in packages})
    plan["runtime"] = runtime
    # Normalize tuples before comparing the persisted scientific identity.
    plan = json.loads(json.dumps(plan))
    if prior is not None and prior != plan:
        changed = sorted(k for k in set(prior) | set(plan) if prior.get(k) != plan.get(k))
        raise ValueError(f"Plan mismatch {changed}. Use the original settings or a fresh run name.")
    if prior is None:
        if args.stage != "pilot" or any(p.name != "plan.tmp" for p in args.out.iterdir()):
            raise ValueError("Pilot required in a fresh folder")
        write_json(path, plan)
    key = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    print("PLAN_READY", key, plan["checkpoint"]["repo"], runtime, args.out, flush=True)
    return key, runtime["dtype"]


def verify_shards(root, spec):
    """Check every byte of each shard and the pinned index before GPU allocation."""
    for name, expected in spec["metadata"].items():
        data = (root / name).read_bytes()
        actual = (hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                  if len(expected) == 40 else hashlib.sha256(data).hexdigest())
        if actual != expected:
            raise ValueError(f"Invalid pinned metadata {name}")
    members = set(scale.read(root / "model.safetensors.index.json")["weight_map"].values())
    if members != set(spec["weights"]):
        raise ValueError("Index does not match the pinned shard list")
    for n, (name, meta) in enumerate(spec["weights"].items(), 1):
        print(f"Verifying shard {n}/{len(members)}", name, flush=True)
        file = root / name
        if file.stat().st_size != meta["bytes"] or scale.digest(file) != meta["sha256"]:
            raise ValueError(f"Damaged checkpoint shard {name}")


def download(args):
    from huggingface_hub import hf_hub_download, snapshot_download
    info = specification(args)
    print("Fetching pinned snapshot", info["repo"], info["revision"], flush=True)
    if args.kind == "head":
        result = target = Path(hf_hub_download(info["repo"], info["filename"],
                                               revision=info["revision"]))
    else:
        result = Path(snapshot_download(info["repo"], revision=info["revision"],
                                        allow_patterns=info["files"], max_workers=2))
        if "weights" in info:
            verify_shards(result, info)
            return result
        target = result / "model.safetensors"
    print("Verifying", target.name, target.stat().st_size, "bytes", flush=True)
    if target.stat().st_size != info["bytes"] or scale.digest(target) != info["sha256"]:
        raise ValueError(f"Corrupt checkpoint {target.name}. Use a clean local cache.")
    return result


class SyntheticScorer:
    """Offline functional test only. Never substituted after a GPU failure."""
    def score(self, prompt):
        seed = int(hashlib.sha256(prompt.encode()).hexdigest()[:12], 16)
        return (torch.randn(features.WIDTH + 2, generator=torch.Generator().manual_seed(seed)),
                len(prompt))

    def close(self):
        pass


def head_factory(args, key, pilot, deadline):
    _, missing = features.audit(args, key, pilot)
    if missing:
        if args.cache_only:
            raise ValueError(f"Cache incomplete. Return to GPU preparation for {len(missing)} tickets.")
        if args.smoke:
            scorer = SyntheticScorer()
        else:
            from .gguf import Scorer
            scorer = Scorer(download(args), gpu=True)
        try:
            if not features.fill(args, key, pilot, scorer, deadline):
                return None
        finally:
            scorer.close()
    table, manifest = features.load(args, key, pilot)
    print("FEATURES_READY", 10 * sum(len(m["tickets"]) for m in manifest), "histories")
    if not pilot:
        record = {"key": key, "blocks": manifest}
        path = args.out / "cache.json"
        if path.exists() and scale.read(path) != record:
            raise ValueError("Feature cache changed since training was started")
        write_json(path, record)
    return lambda: features.ResidualHead(table, args.rank)


def qlora_factory(args, dtype):
    if args.smoke:
        torch.manual_seed(42)
        policy = TinyPolicy()
    else:
        precision = torch.bfloat16 if dtype == "bf16" else torch.float16
        if args.model in ("20B", "35B"):
            from .moe import load_policy
            policy = load_policy(download(args), args.model, precision)
        else:
            from .qlora import load_policy
            policy = load_policy(download(args), precision)
    model = adapt(policy, args.rank).eval()
    targets = [layer for layer in model.modules() if isinstance(layer, LoRALinear)]
    print("MODEL_READY", len(targets), "adapter projections",
          sum(p.numel() for p in model.parameters() if p.requires_grad), "trainable parameters")

    @torch.no_grad()
    def reset():
        # scale.execute seeds the initializer before invoking this factory.
        model.zero_grad(set_to_none=True)
        for layer in targets:
            torch.nn.init.kaiming_uniform_(layer.A, a=math.sqrt(5))
            layer.B.zero_()
        return model
    return reset


def study_report(args, key, attachments=()):
    extras = list(attachments)
    if args.kind == "head":
        if scale.read(args.out / "cache.json")["key"] != key:
            raise ValueError("Incompatible feature manifest")
        extras.append("cache.json")
    # Check missing arms before publishing a new evidence bundle.
    rows = {}
    for name, params in scale.names(args):
        row = scale.checked(args.out / name, key + "/" + name, args.steps, params)
        if row is None:
            raise ValueError(f"Incomplete study. Missing {name}")
        rows[name] = row
    diagnostic = {}
    for label in scale.conditions(args.study):
        group = [rows[f"{label}-{seed}"] for seed in args.seeds]
        diagnostic[label] = dict(
            mean_initial=mean(r["initial"]["balanced"] for r in group),
            mean_final=mean(r["final"]["balanced"] for r in group),
            mean_tied=mean(r["tied_fraction"] for r in group),
            mean_generated_actions=mean(r["generated_actions"] for r in group),
            max_lag=max(r["lag_max"] for r in group),
            trainable=group[0]["trainable"])
    write_json(args.out / "diagnostics.json", diagnostic)
    scale.report(args, key, attachments=[*extras, "diagnostics.json"])


def run(args, deadline):
    key, dtype = identity(args)
    if args.stage == "report":
        return study_report(args, key)
    pilot = args.stage == "pilot"
    path = args.out / "pilot.json"
    result = scale.read(path) if path.exists() else None
    if result and result["key"] != key + "/pilot":
        raise ValueError("Pilot mismatch")
    if not pilot and not result:
        raise ValueError("Run a pilot first")
    if result:
        estimate = scale.advise(args, result)
        if pilot:
            print("PILOT_READY", path)
            return
        if all(scale.checked(args.out / n, key + "/" + n, args.steps, p)
               for n, p in scale.names(args)):
            print("TRAINING_COMPLETE • all arms reused")
            return
        slow = estimate["estimated_serial_minutes"][1] + result["projected_feature_minutes"]
        if slow > args.budget_hours * 60 and not args.smoke:
            raise ValueError("Pilot exceeds allocation. Reduce matched steps under fresh run names.")
    start = perf_counter()
    if args.kind == "head":
        factory = head_factory(args, key, pilot, deadline)
    else:
        factory = qlora_factory(args, dtype)
    if factory is None or perf_counter() >= deadline:
        print("PAUSED • preparation. Resume with the same run name.")
        return
    if pilot:
        prepare_s = perf_counter() - start
        result = scale.execute(args, key + "/pilot", dtype, args.out / "pilot",
                               dict(seed=7, **scale.conditions(args.study)["cutoff-B"]),
                               deadline, pilot=True, prepared_model=factory)
        extra = 0
        if args.kind == "head":
            parts, missing = features.audit(args, key, False)
            extra = max(m["seconds"] / len(m["tickets"]) for m in parts) * len(missing) / 60
        result.update(prepare_seconds=prepare_s, projected_feature_minutes=extra)
        write_json(path, result)
        scale.advise(args, result)
        print("Further scoring allowance (min)", round(extra, 2),
              "• initial success", result["initial"], "• tied groups", result["tied_fraction"],
              "• peak Torch bytes", result["peak_allocated_bytes"])
        print("PILOT_READY", path)
        return
    for name, params in scale.names(args):
        folder = args.out / name
        if scale.checked(folder, key + "/" + name, args.steps, params):
            print("Reused", name)
            continue
        if perf_counter() >= deadline or not scale.execute(
                args, key + "/" + name, dtype, folder, params, deadline, prepared_model=factory):
            print("PAUSED • rerun unchanged to resume", args.out)
            return
    print("TRAINING_COMPLETE", args.out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["qlora", "head"], required=True)
    p.add_argument("--model", choices=["4B", "9B", "20B", "35B"], required=True)
    p.add_argument("--stage", choices=["pilot", "train", "report"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--minutes", type=float, default=175)
    p.add_argument("--cache-only", action="store_true", help="Train from existing complete features")
    p.add_argument("--smoke", action="store_true", help="Offline synthetic checks only")
    args = p.parse_args(argv)
    if args.kind == "qlora" and args.cache_only:
        p.error("QLoRA requires a live base")
    if (not 0 < args.minutes <= 180 or min(args.steps, args.checkpoint_every) < 1
            or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0):
        p.error("Use 0 < minutes <= 180, positive steps/interval, unique nonnegative seeds")
    args.device = "cpu" if args.kind == "head" or args.smoke else "cuda"
    args.rank, args.size, args.groups = 8, 4, 2
    args.study, args.budget_hours, args.eval_tickets = "ablation", 3, 16
    args.lr = 1e-4 if args.kind == "qlora" else 1e-3
    Config(steps=args.steps, groups=args.groups, size=args.size, eval_tickets=args.eval_tickets,
           lr=args.lr).validate(1)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1 if args.device == "cpu" else 2)
    run(args, perf_counter() + args.minutes * 60)


if __name__ == "__main__":
    main()
