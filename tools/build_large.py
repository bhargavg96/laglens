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
from large import gguf, qlora

BOOKS = {
    "01_Qwen_4B": ("4B", "qlora", "Qwen3.5-4B", "02_Qwen_9B"),
    "02_Qwen_9B": ("9B", "qlora", "Qwen3.5-9B", "03_GPT_OSS_20B"),
    "03_GPT_OSS_20B": ("20B", "head", "gpt-oss-20b", "04_Qwen_35B"),
    "04_Qwen_35B": ("35B", "head", "Qwen3.6-35B-A3B", "05_Serving"),
}
SETUP = r'''
from pathlib import Path
import os, re, sys, time, json, subprocess, shutil
started = time.monotonic()
NOTEBOOK, MODEL, KIND = __BOOK__
RUN_NAME = "swap-01"  # @param {type:"string"}
RUN_FULL = False  # @param {type:"boolean"}
REPORT_ONLY = False  # @param {type:"boolean"}
CACHE_ONLY = False  # head only, after all features have been committed
STEPS = __STEPS__  # @param {type:"integer"}
SEEDS = __SEEDS__
CHECKPOINT_EVERY = 10
SESSION_MINUTES = 175  # @param {type:"integer"}
BUDGET_MINUTES = 180
LOCAL = Path("/content/laglens-scale-v3")
ROOT = Path("/content/drive/MyDrive/LagLens/v3")
smoke = os.getenv("LL_SCALE_SMOKE")
if smoke:
    LOCAL, ROOT = Path(smoke)/"runtime", Path(smoke)/"mock-drive"
    STEPS, SEEDS, CHECKPOINT_EVERY = 5, [11], 2
    RUN_FULL = True
    REPORT_ONLY = os.getenv("LL_REPORT") == "1"
    print("SYNTHETIC CPU SMOKE • no external model or Google Drive")
else:
    from google.colab import drive
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Reconnect Drive")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", RUN_NAME):
    raise ValueError("Invalid run name")
if not 0 < SESSION_MINUTES <= 180 or (CACHE_ONLY and KIND != "head"):
    raise ValueError("Check the session length or cache mode")
out = ROOT / NOTEBOOK / RUN_NAME
if REPORT_ONLY and not (out/"plan.json").exists():
    raise FileNotFoundError(out)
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
def minutes_left():
    total = BUDGET_MINUTES - 3 - spent()/60
    return min(total, SESSION_MINUTES - (time.monotonic() - started)/60)
print("LagLens 3.0", NOTEBOOK, MODEL, KIND, "| Python", sys.version.split()[0])
print(out, "| existing files", any(out.iterdir()), "| previous minutes", round(prior_seconds/60, 1))
print("14 conditions ×", len(SEEDS), "seeds ×", STEPS, "steps =", 14*len(SEEDS)*STEPS, "updates")
print("Report only" if REPORT_ONLY else "Pilot and full study" if RUN_FULL else "Pilot only")
if not REPORT_ONLY and minutes_left() <= 0:
    raise RuntimeError("PAUSED • allocation exhausted. Do not reset a run to bypass the budget.")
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
           PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
env.pop("PYTHONPATH", None)
def command(*cmd):
    proc = subprocess.Popen(list(map(str, cmd)), cwd=source, env=env)
    try:
        while True:
            try:
                code = proc.wait(timeout=15)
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
    gpu_needed = not (REPORT_ONLY or CACHE_ONLY)
    if gpu_needed:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free,compute_cap,driver_version",
            "--format=csv,noheader,nounits"], text=True).splitlines()[0]
        model_name, free, capability, driver = [s.strip() for s in gpu.split(",")]
        print("Device, free MiB, capability, driver", gpu)
        required = {"4B":9000, "9B":13200, "20B":14000, "35B":19800}[MODEL]
        if int(free) < required or float(capability) < 7.5:
            raise RuntimeError(f"Need >= {required} MiB free and capability >= 7.5. Select a fresh L4.")
        ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])/2**20
        print("Available host GiB", round(ram,1))
        if ram < 5:
            raise RuntimeError("Use a fresh VM with at least 5 GiB host memory available")
    requirements = __REQS__ if gpu_needed else ["numpy==1.26.4"]
    backend = "cu128" if gpu_needed and KIND=="qlora" else "cpu"
    key = hashlib.sha256(str([requirements,backend,"2.10.0"]).encode()).hexdigest()[:12]
    venv = LOCAL / ("venv-" + key)
    uv = LOCAL / "bootstrap/bin/uv"
    python = venv/"bin/python"
    needed = {"4B":20, "9B":25, "20B":22, "35B":27}[MODEL] if gpu_needed else 2
    free_disk = shutil.disk_usage(LOCAL).free/2**30
    print("Available local GiB", round(free_disk,1), "| Python 3.12", backend)
    if free_disk < (needed if not python.exists() else 2):
        raise RuntimeError(f"Use a fresh runtime with at least {needed} GiB free local disk")
    if not uv.exists():
        command(sys.executable,"-m","pip","install","--target",LOCAL/"bootstrap","--no-deps","uv==0.11.0")
    if not python.exists():
        command(uv,"venv","--python","3.12","--managed-python",venv)
    command(uv,"pip","install","--python",python,"--torch-backend",backend,"torch==2.10.0",*requirements)
    command(uv,"pip","check","--python",python)
    env["PATH"] = str(venv/"bin") + os.pathsep + env["PATH"]
    command(python,"-c","import torch,sys; print(sys.version, torch.__version__, torch.version.cuda)")
print("ENV_READY", python)
'''
RUN = r'''
def launch(stage):
    if stage != "report" and minutes_left() < 0.25:
        print("PAUSED • no time left in this session")
        return False
    command(python,"-m","large.study","--model",MODEL,"--kind",KIND,"--stage",stage,"--out",out,
            "--steps",STEPS,"--seeds",*SEEDS,"--checkpoint-every",CHECKPOINT_EVERY,
            "--minutes", (60 if stage=="report" else minutes_left()),
            *(["--smoke"] if smoke else []), *(["--cache-only"] if CACHE_ONLY else []))
    return True
pilot_file = out/"pilot.json"
if not REPORT_ONLY:
    launch("pilot")
    if pilot_file.is_file():
        pilot = json.loads(pilot_file.read_text())
        slow_minutes = pilot["estimated_serial_minutes"][1] + pilot["projected_feature_minutes"]
        print("Slow scenario incl remaining scoring",round(slow_minutes,2),"min. Budget left",
              round(BUDGET_MINUTES-spent()/60,2),"min")
        print("Initial exact success",pilot["initial"],"• pilot tied fraction",pilot["tied_fraction"])
        if pilot["tied_fraction"] == 1:
            print("All pilot groups tied. Inspect the starting probabilities for saturation.")
        if not RUN_FULL:
            print("PILOT_READY • inspect costs across the five notebooks before setting RUN_FULL")
    else:
        print("PAUSED • repeat preparation with the same settings")
'''
TRAIN = r'''
if RUN_FULL and not REPORT_ONLY and pilot_file.is_file():
    if not (out/"started.json").is_file():
        if slow_minutes > BUDGET_MINUTES-3-spent()/60 and not smoke:
            raise RuntimeError("PAUSED • projection exceeds allocation. Freeze a smaller matched horizon in new run folders.")
        tmp = out/"started.tmp"
        tmp.write_text(json.dumps({"projected_minutes": slow_minutes, "spent_seconds":spent()}))
        tmp.replace(out/"started.json")
    launch("train")
    print("Elapsed including previous sessions",round(spent()/60,2),"minutes")
'''
REPORT = r'''
import zipfile
def report():
    launch("report")
    with zipfile.ZipFile(out/"evidence.zip") as z:
        if z.testzip():
            raise RuntimeError("Archive integrity check failed")
        comparison = json.loads(z.read("comparison.json"))
        diagnostic = json.loads(z.read("diagnostics.json"))
    print("Within-model delay penalty reduction, percentage points")
    print([round(100*x,2) for x in comparison["cutoff_minus_ordered_penalty"]["by_seed"]])
    for label, row in diagnostic.items():
        print(f'{label:18} initial {row["mean_initial"]:.3f}  final {row["mean_final"]:.3f}  '
              f'tied {row["mean_tied"]:.3f}  max lag {row["max_lag"]}')
    print("EVIDENCE_READY",out/"evidence.zip")
if REPORT_ONLY or (RUN_FULL and all(
        (out/f"{arm}-{s}"/"summary.json").is_file()
        for s in SEEDS for arm in json.loads((out/"plan.json").read_text())["arms"])):
    report()
else:
    print("Analysis deferred until every arm is committed.")
'''

def build(name):
    model, kind, title, following = BOOKS[name]
    primary = kind == "qlora"
    module = qlora if primary else gguf
    spec = (qlora.QLORA if primary else gguf.GGUF)[model]
    files = {}
    for folder in ("laglens", "large"):
        for f in sorted((ROOT/folder).glob("*.py")):
            if f.name not in ("local.py", "serve.py"):
                files[f.relative_to(ROOT).as_posix()] = f.read_text()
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
        cells.append(row)
    device = {"4B":"T4 or L4", "9B":"L4 preferred, T4 subject to the memory pilot",
              "20B":"L4 preferred, T4 requires 14,000 MiB free", "35B":"L4 only within this plan"}[model]
    mode = ("Train rank-eight query and value adapters on the 4-bit text checkpoint. "
            "The policy recomputes both decisions at each rollout and gradient step. "
            "FP16 on T4, BF16 on L4, FP32 adapters and likelihoods." if primary else
            "Score the frozen GGUF with CUDA llama.cpp. Save the A/B logits and 1,024 fixed vocabulary probes "
            "per history. Train a rank-eight residual output head on CPU with freshly sampled actions. "
            "All backbone weights stay fixed. A cache hit measures no GPU generation throughput.")
    cell("intro", f"""# LagLens {name[:2]} · {title}
**Does making a tool slow change what a pretrained policy learns?** Swap the wait between two
equally frequent skills and compare the change in success on held-out tickets.

**{device}.** Select a GPU and run all cells. Authorize Drive. The first run ends after a pilot.
Allow up to three hours including installation and checkpointing. No GPU timing has been measured yet.

{mode}

[Checkpoint](https://huggingface.co/{spec['repo']}/tree/{spec['revision']}) · {spec['bytes']/1e9:.2f} GB of weights ·
[Protocol and limits](https://github.com/bhargavg96/laglens/blob/main/LARGE.md)
""")
    setup = (SETUP.replace("__BOOK__",repr((name,model,kind))).replace("__STEPS__","48" if primary else "240")
                  .replace("__SEEDS__","[11, 12, 13]" if primary else "[11, 12, 13, 14, 15]"))
    cell("configuration",setup,True)
    cell("source-guide","## 1 · Verify the embedded code\nThe notebook restores a versioned Python package on the VM. Weight files stay off Drive.")
    cell("source",package,True)
    cell("environment-guide","## 2 · Audit resources and install isolated dependencies\nA memory check is a screen. The pilot must complete a real backward pass before committing the study.")
    cell("environment",ENV.replace("__REQS__",repr(module.REQUIREMENTS)),True)
    step = ("The pilot uses the full model, both turns, evaluation, four updates and a durable save." if primary else
            "The pilot scores 260 histories for its training and evaluation tickets. The full run covers 2,080. "
            "Each shard holds at most 80 histories. CACHE_ONLY allows a CPU restart after all shards are prepared.")
    cell("pilot-guide",f"""## 3 · Run the pilot
{step} Check the two timing projections, setup cost, remaining budget, tied rewards and memory.
Do not select a horizon from the outcome. Keep the same horizon within each study pair.
Budget for setup on each reconnection. Abrupt disconnects can omit the most recent time entry.""")
    cell("pilot",RUN,True)
    cell("train-guide","""## 4 · Train after the cost check
Set **RUN_FULL=True** and run all cells again. The fourteen arms cover two delay directions for cutoff,
keep, ordered, four-slot cutoff, synchronous and uncorrected keep, plus two equal-delay controls.
Only one writer may use a folder. A PAUSED run resumes with unchanged settings. The latest uncommitted
feature block or updates since the last checkpoint may repeat. Google Drive sync can lag.""")
    cell("training",TRAIN,True)
    cell("report-guide","""## 5 · Check the paired evidence
After TRAINING_COMPLETE this runs automatically. On a fresh CPU runtime set **REPORT_ONLY=True**
to rebuild from the saved predictions and traces. Positive values mean ordering reduced the measured
delay penalty. Examine every seed, tied groups and starting success before interpreting the result.""")
    cell("analysis",REPORT,True)
    cell("next", f"""Keep **{name}/RUN_NAME/evidence.zip** in MyDrive/LagLens/v3.
Next pilot → [{following}](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/{following}.ipynb).
Each notebook has an independent folder. Keep the archives separate by model.""")
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU",
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        colab=dict(name=name+".ipynb")),cells=cells)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", type=Path)
    p.add_argument("--notebook", choices=list(BOOKS))
    args = p.parse_args()
    for name in ([args.notebook] if args.notebook else BOOKS):
        target = ROOT / "notebooks" / (name+".ipynb")
        notebook = build(name)
        data = json.dumps(notebook, indent=1, ensure_ascii=False)+"\n"
        if args.check or args.smoke:
            if target.read_text()!=data:
                raise ValueError(f"Rebuild {target}")
        else:
            target.write_text(data)
        if args.smoke:
            assembled = "\n".join("".join(c["source"]) for c in json.loads(target.read_text())["cells"]
                                  if c["cell_type"]=="code")
            for report in ("0","1"):
                env = dict(os.environ, LL_SCALE_SMOKE=str(args.smoke.resolve()), LL_REPORT=report)
                result = subprocess.run([sys.executable,"-"],input=assembled,text=True,env=env,
                                        stdout=subprocess.PIPE,check=True)
                if "EVIDENCE_READY" not in result.stdout:
                    raise ValueError(result.stdout)
                print(name, "report" if report=="1" else "train", result.stdout.strip().splitlines()[-1])
        print("Verified", target.name)


if __name__ == "__main__":
    main()
