"""Generate and exercise the exact four self-contained model notebooks."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from large import matched, qlora
from large.moe_assets import MOE

BOOKS = {name: model for model, name in matched.BOOKS.items()}
TITLES = {"4B":"Qwen3.5-4B", "9B":"Qwen3.5-9B",
          "20B":"gpt-oss-20b", "35B":"Qwen3.6-35B-A3B"}

SETUP = r'''
from pathlib import Path
import os, re, sys, time, json, subprocess, shutil
started = time.monotonic()
NOTEBOOK, MODEL = __BOOK__
RUN_NAME = "swap-01"  # @param {type:"string"}
RUN_FULL = False  # @param {type:"boolean"}
REPORT_ONLY = False  # @param {type:"boolean"}
SESSION_MINUTES = 180  # @param {type:"integer"}
BUDGET_MINUTES = 180
LOCAL = Path("/content/laglens-scale-v4")
ROOT = Path("/content/drive/MyDrive/LagLens/v4")
books = __BOOKS__
smoke = os.getenv("LL_SCALE_SMOKE")
if smoke:
    LOCAL, ROOT = Path(smoke)/"runtime", Path(smoke)/"mock-drive"
    RUN_FULL = os.getenv("LL_STAGE") == "train"
    REPORT_ONLY = os.getenv("LL_STAGE") == "report"
    print("SYNTHETIC CPU SMOKE • no external model or Google Drive")
else:
    from google.colab import drive
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Reconnect Drive")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", RUN_NAME):
    raise ValueError("Invalid run name")
if not 3 < SESSION_MINUTES <= 180 or BUDGET_MINUTES != 180:
    raise ValueError("Check session length and budget")
out = ROOT / NOTEBOOK / RUN_NAME
study_dir = out/"study"
if REPORT_ONLY and not (study_dir/"plan.json").exists():
    raise FileNotFoundError(study_dir)
LOCAL.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
ledger = out.parent / (RUN_NAME + ".time.json")
prior_seconds = json.loads(ledger.read_text())["seconds"] if ledger.exists() else 0
def spent():
    return prior_seconds + time.monotonic() - started
def save_time():
    if not REPORT_ONLY:
        tmp = ledger.with_suffix(".tmp")
        tmp.write_text(json.dumps({"seconds": spent()}))
        tmp.replace(ledger)
def minutes_left(reserve=3):
    total = BUDGET_MINUTES - reserve - spent()/60
    return min(total, SESSION_MINUTES - reserve - (time.monotonic() - started)/60)
print("LagLens 4.0", NOTEBOOK, MODEL, "QLoRA | Python", sys.version.split()[0])
print(out, "| existing files", any(out.iterdir()), "| previous minutes", round(prior_seconds/60, 1))
print("14 conditions × 3 paired seeds • common horizon selected from 48, 32, 24, 16, 12, 8")
print("Report only" if REPORT_ONLY else "Pilot and matched study" if RUN_FULL else "Pilot only")
if not REPORT_ONLY and minutes_left() <= 0:
    raise RuntimeError("BUDGET_PAUSED • allocation exhausted. Use REPORT_ONLY for completed runs.")
'''
RESTORE = r'''
# @title Verify the embedded study code
import base64, hashlib, zlib, tempfile
source_id = "__HASH__"
bundle = (
__PAYLOAD__
)
raw = zlib.decompress(base64.b64decode(bundle, validate=True))
if hashlib.sha256(raw).hexdigest() != source_id:
    raise ValueError("Invalid source archive")
files = json.loads(raw)
if not all(re.fullmatch(r"(laglens|large)/[A-Za-z_]+\.py", f) for f in files):
    raise ValueError("Invalid source path")
source = LOCAL / source_id
if not source.exists():
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        stage = Path(tmp)/"src"
        for name, content in files.items():
            path = stage/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
        stage.rename(source)
if source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
    raise ValueError("Links in source tree")
found = {f.relative_to(source).as_posix():f.read_bytes().decode() for f in source.rglob("*") if f.is_file()}
if found != files:
    raise ValueError("Local source changed. Reconnect with a fresh VM.")
print("SOURCE_READY", source_id, source)
'''
ENV = r'''
python = sys.executable
env = dict(os.environ, HF_HOME=str(LOCAL/"hf"), PYTHONDONTWRITEBYTECODE="1",
           PYTHONUNBUFFERED="1", PYTORCH_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
env.pop("PYTHONPATH", None)
def command(*cmd):
    proc = subprocess.Popen(list(map(str, cmd)), cwd=source, env=env)
    try:
        while True:
            try:
                if not REPORT_ONLY and minutes_left(reserve=0) <= 0:
                    raise TimeoutError("BUDGET_PAUSED • time limit reached, last committed checkpoint kept")
                timeout = 10 if REPORT_ONLY else max(.05, min(10, 60*minutes_left(0)))
                code = proc.wait(timeout=timeout)
                if code:
                    raise subprocess.CalledProcessError(code, cmd[:4])
                break
            except subprocess.TimeoutExpired:
                save_time()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        save_time()

if not smoke:
    gpu_needed = not REPORT_ONLY
    if gpu_needed:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free,compute_cap,driver_version",
            "--format=csv,noheader,nounits"], text=True).splitlines()[0]
        model_name, free, capability, driver = [s.strip() for s in gpu.split(",")]
        print("Device, free MiB, capability, driver", gpu)
        required = {"4B":9000, "9B":13200, "20B":16500, "35B":20700}[MODEL]
        if "L4" not in model_name.split() or int(free) < required or float(capability) < 8:
            raise RuntimeError(f"Need an L4 with >= {required} MiB free. Reconnect to an idle L4.")
        ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])/2**20
        print("Available host GiB", round(ram,1))
        if ram < (9 if MODEL in ("20B","35B") else 5):
            raise RuntimeError("Use a fresh L4 VM with more available host memory")
    requirements = __REQS__ if gpu_needed else ["numpy==2.3.5"]
    backend = "cu128" if gpu_needed else "cpu"
    key = hashlib.sha256(str([requirements,backend,"2.10.0"]).encode()).hexdigest()[:12]
    venv = LOCAL / ("venv-" + key)
    uv = LOCAL / "bootstrap/bin/uv"
    python = venv/"bin/python"
    # Subtract only already-cached weight blobs, never assume that an environment
    # means a model download succeeded. A fresh VM may need all weights again.
    checkpoint = __CHECKPOINT__
    blobs = LOCAL/"hf"/"hub"/("models--"+checkpoint["repo"].replace("/","--"))/"blobs"
    weights = checkpoint["weights"]
    missing_gib = sum(v["bytes"] for v in weights if not (blobs/v["sha256"]).is_file()
                      or (blobs/v["sha256"]).stat().st_size != v["bytes"])/2**30
    needed = missing_gib + (4 if python.exists() else 21) if gpu_needed else 2
    free_disk = shutil.disk_usage(LOCAL).free/2**30
    print("Available local GiB",round(free_disk,1),"| needed",round(needed,1),"| Python 3.12",backend)
    if free_disk < needed:
        raise RuntimeError(f"Allow at least {needed:.1f} GiB on the local VM disk. No model downloaded.")
    if not uv.exists():
        command(sys.executable,"-m","pip","install","--target",LOCAL/"bootstrap","--no-deps","uv==0.11.0")
    if not python.exists():
        command(uv,"venv","--python","3.12","--managed-python",venv)
    command(uv,"pip","install","--no-cache","--python",python,"--torch-backend",backend,"torch==2.10.0",*requirements)
    command(uv,"pip","check","--python",python)
    env["PATH"] = str(venv/"bin") + os.pathsep + env["PATH"]
    command(python,"-c","import torch,sys; print(sys.version, torch.__version__, torch.version.cuda)")
print("ENV_READY", python)
'''
RUN = r'''
def launch(stage):
    remaining = minutes_left()
    if stage != "report" and remaining < .25:
        print("PAUSED • no time left in this session")
        return
    command(python,"-m","large.matched","--model",MODEL,"--stage",stage,"--root",ROOT,"--run",RUN_NAME,
            "--spent",0 if stage=="report" else spent(),
            "--setup",0 if stage=="report" else time.monotonic()-started,
            "--minutes",60 if stage=="report" else remaining,
            *(["--smoke"] if smoke else []))

pilot_file = out/"pilot.json"
if not REPORT_ONLY:
    launch("pilot")
    if pilot_file.exists():
        pilot = json.loads(pilot_file.read_text())
        print("PILOT_READY", MODEL, "• trainable", pilot["probe"]["trainable"])
        print("Initial exact success",pilot["initial"],"• tied fraction",pilot["tied_fraction"])
        if pilot["tied_fraction"] == 1:
            print("All pilot groups tied. The gradient check used a separate numerical fixture.")
        missing = [book for book in books if not (ROOT/book/RUN_NAME/"pilot.json").is_file()]
        print("Other pilots needed",missing) if missing else print("All four pilot files found.")
        if not RUN_FULL:
            print("Review timing and peak memory. After all four pilots, set RUN_FULL=True and run all cells.")
    else:
        print("PAUSED • repeat preparation with the same settings")
'''
TRAIN = r'''
if RUN_FULL and not REPORT_ONLY and pilot_file.is_file():
    launch("train")
    print("Elapsed across invocations",round(spent()/60,2),"minutes")
'''
REPORT = r'''
import zipfile
def complete():
    if not (study_dir/"plan.json").exists():
        return False
    plan = json.loads((study_dir/"plan.json").read_text())
    return all((study_dir/f"{arm}-{seed}"/"summary.json").is_file()
               for seed in plan["seeds"] for arm in plan["arms"])
if REPORT_ONLY or (RUN_FULL and complete()):
    launch("report")
    with zipfile.ZipFile(study_dir/"evidence.zip") as z:
        if z.testzip():
            raise RuntimeError("Archive integrity check failed")
        plan = json.loads(z.read("plan.json"))
        comparison = json.loads(z.read("comparison.json"))
        diagnostic = json.loads(z.read("diagnostics.json"))
    print(plan["model"],plan["kind"],plan["steps"],"updates per arm",plan["seeds"])
    print("Within-model delay penalty reduction, percentage points")
    print([round(100*x,2) for x in comparison["cutoff_minus_ordered_penalty"]["by_seed"]])
    for label, row in diagnostic.items():
        print(f'{label:18} initial {row["mean_initial"]:.3f}  final {row["mean_final"]:.3f}  '
              f'tied {row["mean_tied"]:.3f}  max lag {row["max_lag"]}')
    print("EVIDENCE_READY",study_dir/"evidence.zip")
    cross = ROOT / ("comparison-" + RUN_NAME + ".json")
    if cross.is_file():
        comparison_rows = json.loads(cross.read_text())
        if comparison_rows["matrix"] != plan["matrix"]:
            raise ValueError("Mismatched study report")
        print("All four models • mean penalty reduction in percentage points")
        for name, row in comparison_rows["models"].items():
            print(name,round(100*row["delay_penalty_reduction"]["mean"],2))
else:
    print("Analysis deferred until every arm is committed.")
'''


def build(name):
    model = BOOKS[name]
    spec = {**qlora.QLORA, **MOE}[model]
    files = {}
    for folder in ("laglens", "large"):
        for f in sorted((ROOT/folder).glob("*.py")):
            if f.name not in ("local.py", "serve.py"):
                files[f.relative_to(ROOT).as_posix()] = f.read_text()
    if not {"large/moe.py","large/moe_assets.py","large/matched.py"} <= files.keys():
        raise ValueError("Missing QLoRA source files")
    raw = json.dumps(files, separators=(",",":")).encode()
    payload = textwrap.wrap(base64.b64encode(zlib.compress(raw,9)).decode(), 112)
    package = RESTORE.replace("__HASH__", hashlib.sha256(raw).hexdigest()).replace(
        "__PAYLOAD__", "\n".join(f'    "{s}"' for s in payload))
    cells = []
    def cell(label, body, code=False):
        row = dict(id=label, cell_type="code" if code else "markdown", metadata={},
                   source=body.strip().splitlines(keepends=True))
        if code:
            row.update(outputs=[], execution_count=None)
            compile(body,label,"exec")
        cells.append(row)
    mode = {
        "4B":"The text-only NF4 checkpoint targets eight pairs of full-attention projections.",
        "9B":"The text-only NF4 checkpoint targets eight pairs of full-attention projections.",
        "20B":"This L4 feasibility pilot loads the NF4 expert checkpoint and adapts the query and value projections of all 24 attention layers. The base experts stay frozen.",
        "35B":"This is the highest-risk L4 pilot. Download 26 original BF16 shards, quantize the text backbone locally to NF4, and train adapters in ten full-attention blocks. A fresh VM needs about 88 GiB of local disk. Check disk *before* downloading."
    }[model]
    cell("intro", f"""# LagLens 4.0 · {name[:2]} · {TITLES[model]}
**Does making one tool slower change what the agent learns?** Each job samples two actions per attempt.
The verifier sees the tool choice and the answer. A simulated queue decides which jobs update the policy.

**Use one NVIDIA L4** and choose **Run all**. Authorize Drive. The first pass runs a pilot.
Run notebooks 01–04 with the same run name. After all four pilots, rerun each with **RUN_FULL=True**.
No real L4 measurements are available yet. Each notebook has a three-hour allocation including preparation.
No API keys or Drive code checkout required.

{mode}

[Source checkpoint](https://huggingface.co/{spec['repo']}/tree/{spec['revision']}) · {spec['bytes']/1e9:.2f} GB of weight files ·
[Research protocol](https://github.com/bhargavg96/laglens/blob/main/LARGE.md)""")
    setup = SETUP.replace("__BOOK__",repr((name,model))).replace("__BOOKS__",repr(list(BOOKS)))
    cell("configuration",setup,True)
    cell("source-guide","## 1 · Verify the embedded code\nEach notebook uses the same code digest. Your Drive holds results. Model weights stay on the VM.")
    cell("source",package,True)
    cell("environment-guide","## 2 · Check GPU, disk and RAM\nThe notebook sets up an isolated CUDA environment. The preflight check cannot guarantee a successful backward pass.")
    weights = list(spec["weights"].values()) if "weights" in spec else [
        {"sha256":spec["sha256"],"bytes":spec["bytes"]}]
    env = ENV.replace("__REQS__",repr(qlora.REQUIREMENTS)).replace(
        "__CHECKPOINT__",repr(dict(repo=spec["repo"], weights=weights)))
    cell("environment",env,True)
    cell("pilot-guide","""## 3 · Prove that the policy can train
Verify the checkpoint, run a separate gradient and AdamW step test, reset the adapters and take
four clipped, group-relative pilot updates. Measure generation, rescoring, backward passes, evaluation,
checkpoint I/O and GPU peaks. Tied rewards can make real updates zero even with working gradients.
No head-only fallback is allowed. Stop if GPU memory runs out. Keep a pilot VM connected only while using it.""")
    cell("pilot",RUN,True)
    cell("train-guide","""## 4 · Run the same experiment across all four sizes
**RUN_FULL=True** uses the largest common horizon that fits the four slow timing projections,
including a cold restart and shutdown reserve. The matrix uses seeds 11–13 and fourteen conditions.
We swap delay for cutoff, keep, ordered, four-slot cutoff, synchronous and uncorrected keep.
The final two conditions hold delays equal. If no horizon fits, BUDGET_PAUSED protects the comparison.

Use one writer per model and run name. On PAUSED, rerun with identical settings while time remains.
At most ten updates normally repeat after a disconnection. Drive sync may lag. Time between notebook
invocations and a lost VM cannot be metered exactly. Disconnect unused runtimes to avoid charges.""")
    cell("training",TRAIN,True)
    cell("report-guide","""## 5 · Read the paired evidence
After TRAINING_COMPLETE the report is built from saved predictions. To repeat it later select a CPU runtime,
set **REPORT_ONLY=True** and run all. Positive values mean ordering reduced the penalty for the slower tool.
Inspect the three individual seeds, initial success and fraction of tied rewards before drawing conclusions.""")
    cell("analysis",REPORT,True)
    following = (list(BOOKS)+["05_Serving"])[list(BOOKS).index(name)+1]
    cell("next",f"""Keep **MyDrive/LagLens/v4/{name}/RUN_NAME/study/evidence.zip**.
Next → [{following}](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/{following}.ipynb).
The fifth notebook measures vLLM and SGLang independently of policy training.""")
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU",
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        colab=dict(name=name+".ipynb")),cells=cells)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", type=Path)
    args = p.parse_args()
    for name in BOOKS:
        target = ROOT / "notebooks" / (name+".ipynb")
        notebook = build(name)
        data = json.dumps(notebook, indent=1, ensure_ascii=False)+"\n"
        if args.check or args.smoke:
            if target.read_text()!=data:
                raise ValueError(f"Rebuild {target}")
        else:
            target.write_text(data)
        print("Verified", target.name,flush=True)
    if args.smoke:
        for stage in ["pilot","train","report"]:
            for name in BOOKS:
                target = ROOT / "notebooks" / (name+".ipynb")
                assembled = "\n".join("".join(c["source"]) for c in json.loads(target.read_text())["cells"]
                                      if c["cell_type"]=="code")
                env = dict(os.environ, LL_SCALE_SMOKE=str(args.smoke.resolve()), LL_STAGE=stage)
                result = subprocess.run([sys.executable,"-"],input=assembled,text=True,env=env,
                                        stdout=subprocess.PIPE,check=True)
                marker = "PILOT_READY" if stage=="pilot" else "EVIDENCE_READY"
                if marker not in result.stdout:
                    raise ValueError(result.stdout)
                print(name,stage,marker,flush=True)


if __name__ == "__main__":
    main()
