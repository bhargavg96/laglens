#!/usr/bin/env python3
"""Build three portable LagLens studies without importing training modules."""

import argparse
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import zlib


ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.0"
STUDIES = {
    "LagLens": dict(model="135M", study="primary", arms=6, hours=2, seeds=list(range(11, 16))),
    "Scale": dict(model="360M", study="primary", arms=6, hours=3, seeds=list(range(11, 16))),
    "Ablations": dict(model="360M", study="ablation", arms=14, hours=5, seeds=list(range(21, 26))),
}
# Hugging Face model metadata with blobs=true. Config files are regular Git blobs.
# The model.safetensors digest is the LFS SHA-256 of the actual weights.
PRESETS = {
    "135M": {
        "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "config": "36293b6099200eb8aeb55ae2c01bca2ba46d80d0",
        "bytes": 269060552,
        "sha256": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    },
    "360M": {
        "revision": "a10cc1512eabd3dde888204e902eca88bddb4951",
        "config": "4f2ae86545bb5c1d4fcc55644deef86be50a7dee",
        "bytes": 723674912,
        "sha256": "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e",
    },
    "1.7B": {
        "revision": "31b70e2e869a7173562077fd711b654946d38674",
        "config": "207e75b189e8d8b72a8966dddcce5502f653e5ba",
        "bytes": 3422777952,
        "sha256": "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8",
    },
}

SETTINGS = r'''
import os
from pathlib import Path
import re
import sys

NOTEBOOK = "__NOTEBOOK__"
MODEL = "__MODEL__"__SELECTOR__
RUN_NAME = "delay-swap-01"  # @param {type:"string"}
RUN_FULL = False  # @param {type:"boolean"}
REPORT_ONLY = False  # @param {type:"boolean"}
MINUTES = 90  # @param {type:"number"}
CHECKPOINT_EVERY = 10  # @param {type:"integer"}
STEPS = 450  # @param {type:"integer"}
SEEDS = __SEEDS__
GROUPS, SIZE, RANK, LEARNING_RATE, EVAL_TICKETS = 2, 4, 8, 0.0001, 16
DTYPE = "auto"
DRIVE_ROOT = Path("/content/drive/MyDrive/LagLens")
LOCAL = Path("/content/laglens")
presets = __PRESETS__
studies = __STUDIES__
spec = studies[NOTEBOOK]
STUDY, BUDGET_HOURS = spec["study"], spec["hours"]
print(NOTEBOOK, "v__VERSION__ | Python", sys.version.split()[0])
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", RUN_NAME):
    raise ValueError("Use a run name with letters, numbers, underscores or hyphens.")

# Only the local, offline notebook test sets this environment variable.
smoke = os.environ.get("LAGLENS_SMOKE_ROOT")
if smoke:
    LOCAL, DRIVE_ROOT = Path(smoke) / "runtime", Path(smoke) / "mock-drive"
    MODEL, RUN_NAME, RUN_FULL = "tiny", "cpu-smoke", True
    STEPS, SEEDS, CHECKPOINT_EVERY, EVAL_TICKETS = 6, ([3, 4] if STUDY == "ablation" else [1, 2]), 2, 2
    REPORT_ONLY = os.environ.get("LAGLENS_SMOKE_REPORT_ONLY") == "1"
    print("OFFLINE CPU SMOKE TEST • synthetic decoder and local files only")
    repo_id, revision = "tiny", "builtin"
else:
    from google.colab import drive
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Drive mount unavailable. Reconnect Drive before continuing.")
    preset = presets[MODEL]
    repo_id = f"HuggingFaceTB/SmolLM2-{MODEL}-Instruct"
    revision = preset["revision"]

device = "cpu" if smoke or REPORT_ONLY else "cuda"
out = DRIVE_ROOT / f"{NOTEBOOK}-{MODEL}" / RUN_NAME
if REPORT_ONLY and not out.is_dir():
    raise FileNotFoundError(f"Select an existing run for reporting. Missing {out}")
print("Model", repo_id, revision)
print("Device", device, "| seeds", SEEDS, "| steps per arm and seed", STEPS)
print("Durable output", out, "| existing state", out.is_dir() and any(out.iterdir()))
print("Mode", "report" if REPORT_ONLY else "pilot and train" if RUN_FULL else "pilot only")
print("Study", STUDY, "| runs", len(SEEDS) * spec["arms"],
      "| optimizer steps", STEPS * len(SEEDS) * spec["arms"])
if not smoke:
    print("Planning targets • real GPU hours require pilots")
    for name, row in studies.items():
        updates = row["arms"] * len(row["seeds"]) * STEPS
        print(f'{name:12} {row["hours"]} h • {updates:,} updates • '
              f'{row["hours"]*3600/updates:.3f} s/update available including overhead')
    print("Serving      1 h • separate measurements | total target 11 GPU-hours")
    if MODEL == "1.7B":
        print("Optional Scale replacement • pilot on L4 before committing this budget.")
LOCAL.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
'''

RESTORE = r'''
# @title Verify the embedded Python package
import base64
import hashlib
import json
import tempfile
import zlib

source_hash = "__SOURCE__"
file_hashes = __FILES__
payload = (
__PAYLOAD__
)
compressed = base64.b64decode(payload, validate=True)
if hashlib.sha256(compressed).hexdigest() != "__BUNDLE__":
    raise ValueError("Embedded bundle is damaged. Use a fresh copy of the notebook.")
files = json.loads(zlib.decompress(compressed))
if set(files) != set(file_hashes) or "scale.py" not in files:
    raise ValueError("Unexpected or missing source files")
digest = hashlib.sha256()
for name, text in sorted(files.items()):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.py", name):
        raise ValueError(f"Unsafe source path {name!r}")
    raw = text.encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != file_hashes[name]:
        raise ValueError(f"Invalid source digest for {name}")
    digest.update(name.encode() + b"\0" + raw)
if digest.hexdigest() != source_hash:
    raise ValueError("Package does not match the expected source digest")

source = LOCAL / source_hash
if not source.exists():
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        stage = Path(tmp) / "source"
        package = stage / "laglens"
        package.mkdir(parents=True)
        for name, text in files.items():
            (package / name).write_bytes(text.encode("utf-8"))
        stage.rename(source)
package = source / "laglens"
if (source.is_symlink() or package.is_symlink() or set(source.iterdir()) != {package}
        or {p.name for p in package.iterdir()} != set(files)):
    raise ValueError("Unexpected files in the runtime source tree. Use a fresh VM.")
for name, checksum in file_hashes.items():
    path = package / name
    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected local source {path}. Use a fresh VM.")
print("Verified", len(files), "Python modules in", source)
print("Source SHA-256", source_hash)
'''

ENVIRONMENT = r'''
import shutil
import subprocess

python = sys.executable
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
           TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0",
           HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
env.pop("PYTHONPATH", None)

def run(*args):
    # Stream subprocess output through the cell, including on Colab.
    with subprocess.Popen(list(map(str, args)), cwd=source, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        status = None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                for marker in ("PILOT_READY", "PAUSED", "TRAINING_COMPLETE", "EVIDENCE_READY"):
                    if marker in line:
                        status = marker
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, process.args)
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise
    return status

print("Local free disk (GiB)", round(shutil.disk_usage(LOCAL).free / 2**30, 1))
print("Drive mount free space reported by OS (GiB)", round(shutil.disk_usage(out).free / 2**30, 1))
print("The Drive mount may report a different value from your cloud quota.")
run(python, "-c", """
import platform, torch, numpy
print("Host", platform.platform(), "| PyTorch", torch.__version__, "| NumPy", numpy.__version__,
      "| CUDA build", torch.version.cuda)
""")
if device == "cuda":
    # Conservative screening estimates for the default short contexts and batch.
    # Sampling happens at dispatch on the learner's model, without a second GPU copy.
    gib = preset["bytes"] / 2**30
    if shutil.disk_usage(LOCAL).free / 2**30 < 2 + 2 * gib:
        raise RuntimeError("Insufficient temporary disk for setup and model staging.")
    run(python, "-c", """
import psutil, sys, torch
if not torch.cuda.is_available():
    raise RuntimeError("Choose a GPU runtime, reconnect and run all cells.")
free, total = torch.cuda.mem_get_info()
ram = psutil.virtual_memory().available / 2**30
size = float(sys.argv[1])
major, minor = torch.cuda.get_device_capability()
native_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
use_bf16 = native_bf16 if sys.argv[2] == "auto" else sys.argv[2] == "bf16"
if use_bf16 and not native_bf16:
    raise RuntimeError("This GPU lacks native BF16. Use auto precision on a fresh run.")
base = (1 if use_bf16 else 2) * size
gpu_needed, host_needed = 3 + base, 2 + 2*base
print(torch.cuda.get_device_name(), "| GPU GiB free / total", round(free/2**30, 2),
      "/", round(total/2**30, 2), "| host GiB available", round(ram, 2),
      "| compute capability", f"{major}.{minor}", "| base weights", "BF16" if use_bf16 else "FP32")
print("Screening estimates in GiB | GPU", round(gpu_needed, 2), "| host", round(host_needed, 2))
if free/2**30 < base:
    raise RuntimeError("Insufficient memory for even the frozen weights. Select a smaller model.")
if free/2**30 < gpu_needed or ram < host_needed:
    print("CAUTION • Low workspace or loading headroom. The pilot may run out of memory.")
""", gib, DTYPE)
    venv = LOCAL / f"lm-4483-py{sys.version_info.major}{sys.version_info.minor}"
    python = venv / "bin" / "python"
    if not python.exists():
        run(sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", venv)
    # Use the host pip module from inside the venv. Never replace kernel packages.
    run(python, "-m", "pip", "--require-virtualenv", "install", "--no-user", "--quiet",
        "transformers==4.48.3", "huggingface_hub==0.34.4", "tokenizers==0.21.4",
        "safetensors==0.5.3")
    # Text only. Do not import an optional torchvision binary from the host.
    startup = venv / "text-only"
    startup.mkdir(exist_ok=True)
    (startup / "sitecustomize.py").write_text("import sys\nsys.modules['torchvision'] = None\n")
    env["PYTHONPATH"] = str(startup)
    run(python, "-c", """
import torch, transformers, huggingface_hub, tokenizers, safetensors
from transformers import LlamaForCausalLM
print("Child PyTorch", torch.__version__, "| Transformers", transformers.__version__,
      "| Hub", huggingface_hub.__version__, "| tokenizers", tokenizers.__version__,
      "| safetensors", safetensors.__version__)
if transformers.__version__ != "4.48.3" or not torch.cuda.is_available():
    raise RuntimeError("The child environment does not match the GPU setup.")
""")
print("ENVIRONMENT_READY", python)
'''

DOWNLOAD = r'''
model = "tiny" if smoke else "unused"
if device == "cuda":
    cache = LOCAL / "models"
    cache.mkdir(exist_ok=True)
    print("Checking the runtime cache for", repo_id, "at", revision)
    run(python, "-c", r"""
from hashlib import sha1, sha256
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
from safetensors import safe_open

repo, cache, preset = sys.argv[1], Path(sys.argv[2]), json.loads(sys.argv[3])
git_blobs = {
    "config.json": preset["config"],
    "generation_config.json": "da6c4d71a43aa7e6f785bdbb28ea5025438a73fa",
    "tokenizer.json": "f922b1797f0c88e71addc8393787831f2477a4bd",
    "tokenizer_config.json": "8c7b22013909450429303ed10be4398bd63f5457",
    "special_tokens_map.json": "44719d2e365acac0637fd25a3acf46494ca45940",
    "merges.txt": "69503b13f727ba3812b6803e97442a6de05ef5eb",
    "vocab.json": "0ad5ecc2035b7031b88afb544ee95e2d49baa484",
}
wanted = [*git_blobs, "model.safetensors"]
dest = cache / preset["revision"]
if not all((dest / name).is_file() for name in wanted):
    snapshot_download(repo, revision=preset["revision"], local_dir=dest, token=False,
                      allow_patterns=wanted, max_workers=3)
for name, expected in git_blobs.items():
    data = (dest / name).read_bytes()
    if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
        raise ValueError(f"Git content mismatch for {name}. Use a fresh runtime.")
weights = dest / "model.safetensors"
if weights.stat().st_size != preset["bytes"]:
    raise ValueError("Incorrect weight file size. Use a fresh runtime.")
print("Checking", weights.stat().st_size, "bytes against the pinned LFS SHA-256")
digest = sha256()
with weights.open("rb") as f:
    while chunk := f.read(8 << 20):
        digest.update(chunk)
if digest.hexdigest() != preset["sha256"]:
    raise ValueError("Weight checksum mismatch. Use a fresh runtime.")
with safe_open(weights, framework="pt", device="cpu") as tensors:
    print("Verified", len(tensors.keys()), "tensors. SHA-256", digest.hexdigest())
""", repo_id, cache, json.dumps(preset))
    model = str(cache / revision)
else:
    print("CPU mode • no downloads, no dependency installs")
env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
print("INPUTS_READY", model)
'''

PILOT = r'''
def launch(stage):
    print("Running", stage, "for", out, flush=True)
    return run(python, "-m", "laglens.scale", "--out", out, "--model", model,
               "--model-id", repo_id, "--revision", revision,
               "--study", STUDY, "--budget-hours", BUDGET_HOURS,
               "--device", "cpu" if stage == "report" else device, "--dtype", DTYPE,
               "--steps", STEPS, "--seeds", *SEEDS, "--groups", GROUPS, "--size", SIZE,
               "--rank", RANK, "--lr", LEARNING_RATE, "--eval-tickets", EVAL_TICKETS,
               "--checkpoint-every", CHECKPOINT_EVERY, "--minutes", MINUTES, "--stage", stage)

pilot_ready = False
if not REPORT_ONLY:
    pilot_ready = launch("pilot") == "PILOT_READY" and (out / "pilot.json").is_file()
    if not pilot_ready:
        raise RuntimeError("Expected PILOT_READY and pilot.json before training.")
    print("Pilot record", out / "pilot.json")
    pilot = json.loads((out / "pilot.json").read_text())
    mean_based, slow = pilot["estimated_serial_minutes"]
    if pilot["checkpoint_every"] != CHECKPOINT_EVERY:
        print("The saved pilot used a different checkpoint interval. Use the CLI projection above.")
    elif not smoke:
        timings = {name: row["serial_minutes"][1] for name, row in pilot["projection_by_arm"].items()}
        worst = max(timings, key=timings.get)
        print(f"{NOTEBOOK} • mean timings {mean_based:.1f} min, slowest timings {slow:.1f} min "
              f"| target {60 * BUDGET_HOURS} min")
        print(f"Longest projected condition {worst} • {timings[worst]:.1f} min across seeds")
        print("Pilot excludes fresh downloads and the pilot itself. Allow time for both.")
        print("Use the slowest timings from each pilot before freezing the common step count.")
        print("Projection / target", round(slow / (60 * BUDGET_HOURS), 2),
              "| values above 1 exceed this notebook's allocation.")
        print("With all 3 pilots, compare the sum of their slow projections + serving + setup "
              "against 10–12 GPU-hours. No settings were changed.")
else:
    print("Report only • pilot skipped.")
'''

TRAIN = r'''
complete = False
if RUN_FULL and not REPORT_ONLY:
    if not pilot_ready:
        raise RuntimeError("Run the pilot cell first.")
    status = launch("train")
    if status == "PAUSED":
        print("Resume by running all cells with the same run name and training settings.")
    elif status == "TRAINING_COMPLETE":
        complete = True
    else:
        raise RuntimeError("Training returned without a completion or pause marker.")
elif not REPORT_ONLY:
    print("Review the pilot. To train, set RUN_FULL to True and rerun all cells.")
'''

REPORT = r'''
import zipfile

if REPORT_ONLY or complete:
    archive = out / "evidence.zip"
    if launch("report") != "EVIDENCE_READY":
        raise RuntimeError("No complete report was produced.")
    with zipfile.ZipFile(archive) as bundle:
        if not bundle.namelist() or bundle.testzip() is not None:
            raise ValueError("Failed to verify the evidence archive.")
        print("Verified", len(bundle.namelist()), "entries")
    print("Evidence", archive, "| bytes", archive.stat().st_size)
else:
    print("Report deferred until training is complete.")
print("Run folder", out)
'''


def source_cell():
    files = {}
    digest = sha256()
    hashes = {}
    for path in sorted((ROOT / "laglens").glob("*.py")):
        if path.name in {"local.py", "serve.py"}:
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected link: {path}")
        raw = path.read_bytes()
        files[path.name] = raw.decode("utf-8")
        digest.update(path.name.encode() + b"\0" + raw)
        hashes[path.name] = sha256(raw).hexdigest()
    if not {"__init__.py", "scale.py", "task.py", "adapter.py", "policy.py"} <= files.keys():
        raise ValueError("LagLens package is incomplete")
    bundle = zlib.compress(json.dumps(files, separators=(",", ":")).encode(), level=9)
    wrapped = textwrap.wrap(base64.b64encode(bundle).decode(), width=112)
    print("Verified source SHA-256", digest.hexdigest())
    return (RESTORE.replace("__SOURCE__", digest.hexdigest())
            .replace("__BUNDLE__", sha256(bundle).hexdigest())
            .replace("__FILES__", json.dumps(hashes, indent=4))
            .replace("__PAYLOAD__", "\n".join(f'    "{line}"' for line in wrapped)))


def notebook(name):
    cells = []
    spec = STUDIES[name]
    model = spec["model"]
    selector = '  # @param ["360M", "1.7B"]' if name == "Scale" else ""
    subtitle = {
        "LagLens": "Can a slow tool stop an agent learning a skill?",
        "Scale": "Does the effect survive a larger checkpoint?",
        "Ablations": "Which part of the scheduling rule matters?",
    }[name]
    description = {
        "LagLens": "Run the first delay swap with SmolLM2-135M-Instruct.",
        "Scale": ("Repeat the six conditions with 360M and the same seeds as LagLens. "
                  "The 1.7B preset can replace 360M after a separate L4 pilot. "
                  "Running both adds a study outside the default allocation."),
        "Ablations": ("Use independent seeds on 360M. Repeat the six primary conditions. "
                      "Add a four-slot cutoff, synchronous training and keeping all jobs without "
                      "the behavior-policy correction, each in both directions. Two more cutoff "
                      "controls use equal seven-tick delays with fixed or randomized pair order."),
    }[name]
    arms = spec["arms"]
    runs = arms * len(spec["seeds"])

    def add(name, body, code=False):
        source = body.strip() + "\n"
        cell = dict(id=name, cell_type="code" if code else "markdown",
                    metadata={}, source=source.splitlines(keepends=True))
        if code:
            compile(source, f"<{name}>", "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("intro", f"""
# {name} · {subtitle}

{description}

An agent must pick the right tool, observe one bit, then copy or invert it. Both tasks cost two actions.
Moving the wait between them isolates whether the learner's cutoff changes which skills get practiced.
We compare dropping stale jobs, accepting all completions, and processing jobs in dispatch order with a smaller queue.

**First run** · Choose a T4 or L4 GPU, run all cells and authorize Drive. The default runs a four-step pilot.
Pilot LagLens, Scale and Ablations before training. Only one runtime should write to a run folder.

**What this measures** · The GPU computes real policy gradients for low-rank adapters on SmolLM2.
The rollout delays and learner clock are simulated. Hardware throughput and multi-GPU scaling require separate measurements.
The saved evaluation measures the probability of both correct actions on new ticket IDs for the same rules.
""")
    add("choices", """
## 1 · Choose a run
Keep the same run name, notebook, model and training settings to resume.
Use a new name to change the science. The 90-minute training window is a soft limit per invocation.
Enable **REPORT_ONLY** to rebuild the archive from a completed run on CPU.
""")
    config = (SETTINGS.replace("__VERSION__", VERSION).replace("__NOTEBOOK__", name)
              .replace("__MODEL__", model).replace("__SELECTOR__", selector)
              .replace("__SEEDS__", json.dumps(spec["seeds"]))
              .replace("__PRESETS__", json.dumps(PRESETS, indent=4))
              .replace("__STUDIES__", json.dumps(STUDIES, indent=4)))
    add("config", config, True)
    add("bundle-info", """
## 2 · Verify the source
The notebook carries the Python package. No checkout is needed. The temporary copy can be rebuilt after a reset.
""")
    add("source", source_cell(), True)
    add("runtime-info", """
## 3 · Check capacity and prepare a separate interpreter
The GPU path reuses the runtime's PyTorch and CUDA. Auto precision keeps the frozen base in FP32 on
[T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) and uses BF16 on
[L4](https://www.nvidia.com/en-us/data-center/l4/) when natively supported. Adapters stay in FP32.
Start with 135M or 360M on T4. The optional 1.7B preset is easier to fit on L4.
Estimates assume short prompts and the default batch.
Check available Drive quota separately. Adapter checkpoints, progress and summaries live on Drive.
""")
    add("runtime", ENVIRONMENT, True)
    add("input-info", f"""
## 4 · Check the frozen model and tokenizer
The model stays on temporary disk. Each preset uses a fixed [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-{model}-Instruct)
revision under Apache 2.0. Only safetensors and configuration/tokenizer files are downloaded.
A fresh runtime needs another download. CPU reporting reads saved results directly.
""")
    add("inputs", DOWNLOAD, True)
    add("pilot-info", f"""
## 5 · Measure a pilot
Wait for **PILOT_READY**. This notebook targets **{spec["hours"]} GPU-hours** for
{arms} conditions × 5 seeds × 450 updates, or {runs * 450:,} updates across {runs} runs. The four pilot steps are separate.
Compare each pilot's slower projection with its allocation. The three training targets total 10 hours,
plus about one hour for Serving. Reserve headroom for setup and repeat sessions.
If the slowest projection relative to its target is too large, choose a matched step count for all three
studies before training. Use a fresh run name and repeat the pilots. Freeze steps and seeds together.
The notebook never changes the plan automatically.
""")
    add("pilot", PILOT, True)
    add("train-info", """
## 6 · Train or resume
Set **RUN_FULL** to true in the first code cell and rerun all cells. A soft timeout prints **PAUSED**.
A lost VM can repeat work since the last saved checkpoint. Continue with the same run until **TRAINING_COMPLETE**.
""")
    add("train", TRAIN, True)
    add("report-info", """
## 7 · Check the evidence
After completion the report runs automatically. To run just this analysis later, select a CPU runtime,
set **REPORT_ONLY** to true with the original run settings, then run all cells. Wait for **EVIDENCE_READY**
and verify that the archive is visible in Drive before closing the session.
""")
    add("report", REPORT, True)
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        "kernelspec": dict(display_name="Python 3", language="python", name="python3"),
        "colab": dict(name=f"{name}.ipynb", provenance=[]),
        "accelerator": "GPU",
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="fail if the generated notebook differs")
    p.add_argument("--notebook", type=lambda n: n.removesuffix(".ipynb"), choices=STUDIES,
                   help="select one notebook (default all for build/check, LagLens for smoke)")
    p.add_argument("--smoke", type=Path, metavar="DIR",
                   help="test the saved notebook offline with tiny CPU runs, without rewriting it")
    args = p.parse_args()
    selected = args.notebook or ("LagLens" if args.smoke else None)
    for name in ([selected] if selected else STUDIES):
        target = ROOT / "notebooks" / f"{name}.ipynb"
        expected = json.dumps(notebook(name), ensure_ascii=False, indent=1) + "\n"
        if args.check or args.smoke:
            if target.read_text(encoding="utf-8") != expected:
                raise SystemExit(f"{name} differs from the repository. Run tools/build_notebook.py.")
        else:
            target.parent.mkdir(exist_ok=True)
            target.write_text(expected, encoding="utf-8")
        print("Notebook", target, flush=True)
    if args.smoke:
        # A fresh interpreter exercises the delivered cells, including bundle restoration.
        source = "\n".join("".join(c["source"]) for c in json.loads(target.read_text())["cells"]
                           if c["cell_type"] == "code")
        env = dict(os.environ, LAGLENS_SMOKE_ROOT=str(args.smoke.resolve()),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        subprocess.run([sys.executable, "-"], input=source, text=True, env=env, check=True)


if __name__ == "__main__":
    main()
