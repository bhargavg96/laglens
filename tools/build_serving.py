"""Build and test the standalone LagLens serving notebook. Uses only the standard library."""

import argparse
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks" / "Serving.ipynb"
FILES = ("__init__.py", "serve.py", "schedule.py")

CONFIG = r'''
from pathlib import Path
import os, re, sys, time

RUN_NAME = "slow-tool-02"  # @param {type:"string"}
RUN_FULL = False  # @param {type:"boolean"}
REPORT_ONLY = False  # @param {type:"boolean"}
BUDGET_MINUTES = 60  # Advisory, including setup.
PAIRS, PILOT_PAIRS, GROUP_SIZE = 48, 12, 4
CONCURRENCY = [2, 6, 12]
ORDER_SEEDS = [11, 29]
DELAY_MS, STEP_MS, CAP = 250, 100, 3
FLEET_USD_HOUR = None  # Optional hourly price for the whole serving allocation.
ROOT = Path("/content/drive/MyDrive/LagLens/serving")
LOCAL = Path("/content/laglens-serving")
VERSION = "2.0"
MODEL = "Qwen/Qwen2.5-0.5B"
REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
VLLM = "0.32.0"

started = time.monotonic()
print("LagLens Serving", VERSION, "| Kernel Python", sys.version.split()[0])
if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", RUN_NAME):
    raise ValueError("Choose a run name using letters, digits, dashes or underscores.")
smoke = os.getenv("LAGLENS_SERVING_SMOKE")
if smoke:
    ROOT, LOCAL = Path(smoke) / "mock-drive", Path(smoke) / "runtime"
    PAIRS, PILOT_PAIRS, DELAY_MS = 3, 2, 1
    RUN_FULL = os.getenv("MOCK_FULL") == "1"
    REPORT_ONLY = os.getenv("MOCK_REPORT") == "1"
    print("OFFLINE MOCK • synthetic responses and local files only")
else:
    from google.colab import drive
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Mount Drive and rerun all cells.")
out = ROOT / RUN_NAME
print("Output", out, "| existing data", out.is_dir() and any(out.iterdir()))
print("Mode", "report" if REPORT_ONLY else "pilot and measure" if RUN_FULL else "pilot only")
if REPORT_ONLY and not (out / "plan.json").is_file():
    raise FileNotFoundError("Report only requires a previously measured run.")
out.mkdir(parents=True, exist_ok=True)
LOCAL.mkdir(parents=True, exist_ok=True)
'''

BUNDLE = r'''
# @title Unpack and verify the embedded client and simulator
from hashlib import sha256
import base64, importlib, json, tempfile, zlib

def digest(data):
    return sha256(data).hexdigest()

source_hash = "__SOURCE__"
file_hashes = __HASHES__
payload = (
__PAYLOAD__
)
data = zlib.decompress(base64.b64decode(payload, validate=True))
if digest(data) != source_hash:
    raise ValueError("Source bundle damaged. Restore the original notebook.")
files = json.loads(data)
if set(files) != {"__init__.py", "schedule.py", "serve.py"}:
    raise ValueError("Unexpected embedded files")
print("Source SHA-256", source_hash)
# A fresh import namespace prevents mixing modules from older uploads.
workspace = Path(tempfile.mkdtemp(prefix="run_", dir=LOCAL))
package = workspace / ("probe_" + source_hash[:16])
package.mkdir()
for name, text in files.items():
    path = package / name
    path.write_bytes(text.encode())
    if digest(path.read_bytes()) != file_hashes[name]:
        raise ValueError("Invalid embedded source " + name)
print("Verified source", package)
sys.path.insert(0, str(workspace))
try:
    serve, schedule = [importlib.import_module(package.name + "." + name)
                       for name in ("serve", "schedule")]
finally:
    sys.path.pop(0)
'''

CHECKS = r'''
import math, shutil, uuid

def publish(path, data):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    if path.read_bytes() != data:
        raise IOError(f"Readback failed for {path}")

def encode(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()

def pin(name, record):
    path = out / name
    if path.is_file():
        if json.loads(path.read_bytes()) != record:
            raise ValueError(f"Identity mismatch in {name}. Restore the original settings or use a new RUN_NAME.")
    else:
        publish(path, encode(record))

if min(PAIRS, PILOT_PAIRS, *CONCURRENCY, GROUP_SIZE, STEP_MS, DELAY_MS) <= 0 or CAP < 0:
    raise ValueError("Use positive sizes, worker counts and durations, and a nonnegative lag cap.")
if len(set(ORDER_SEEDS)) != 2 or len(ORDER_SEEDS) != 2 or len(set(CONCURRENCY)) != len(CONCURRENCY):
    raise ValueError("Specify two distinct dispatch seeds and unique concurrency levels.")
delays = {"equal": (0, 0), "slow-A": (DELAY_MS, 0), "slow-B": (0, DELAY_MS)}
flags = ["--dtype", "half", "--max-model-len", "512", "--generation-config", "vllm",
         "--max-num-seqs", "24", "--gpu-memory-utilization", "0.65",
         "--enforce-eager", "--attention-backend", "TRITON_ATTN", "--no-enable-prefix-caching"]
# Reverse the entire first block to balance early and late positions.
grid = [(workers, label) for workers in CONCURRENCY for label in delays]
protocol = {}
for block, seed in enumerate(ORDER_SEEDS, 1):
    for workers, label in (grid if block == 1 else reversed(grid)):
        a, b = delays[label]
        name = f"b{block}-c{workers:02d}-{label}"
        protocol[name] = dict(model=MODEL, pairs=PAIRS, group_size=GROUP_SIZE, concurrency=workers,
                              order_seed=seed, fixed_order=False, fleet_usd_hour=FLEET_USD_HOUR,
                              delay_a_ms=a, delay_b_ms=b)
cases = list(protocol)
plan = dict(notebook=VERSION, source=source_hash, source_files=file_hashes, revision=REV,
            backend="offline-mock" if smoke else "vllm-" + VLLM, launch=flags,
            cases=protocol, order=cases, pilot_pairs=PILOT_PAIRS, replay=dict(step_ms=STEP_MS, cap=CAP))
run_id = digest(encode(plan))
if not (out / "plan.json").exists() and any(out.glob("*.done.json")):
    raise ValueError("Missing plan for a committed run. Restore the run before continuing.")
pin("plan.json", plan)
print("Plan SHA-256", run_id)
print(len(cases), "units ×", PAIRS, "pairs × 2 lanes ×", GROUP_SIZE, "samples =",
      len(cases) * PAIRS * 2 * GROUP_SIZE, "measured rollouts")
print("Checkpoint", MODEL, REV)
print("Local free GiB", round(shutil.disk_usage(LOCAL).free / 2**30, 2),
      "| Drive mount reports", round(shutil.disk_usage(out).free / 2**30, 2), "GiB free")

def validate(trace_path, summary, config):
    jobs = schedule.load_trace(trace_path)
    rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
    order = list(serve.dispatch_lanes(config["pairs"], config["order_seed"], False))
    if [j.lane for j in jobs] != order or summary["config"] != config:
        raise ValueError("Order, pair count or settings mismatch")
    for row in rows:
        if (row["delay_ms"] != config["delay_" + row["lane"].lower() + "_ms"]
                or len(row["rewards"]) != GROUP_SIZE or len(row["turns"]) != 2
                or any(len(turn) != GROUP_SIZE for turn in row["turns"])
                or any(r not in (0, 1) for r in row["rewards"])
                or row["tokens"] <= 0 or row["prompt_tokens"] <= 0):
            raise ValueError(f"Invalid group {row['id']}")
    wall = summary["wall_s"]
    if not math.isfinite(wall) or wall <= 0 or summary != dict(
            serve.summarize(rows, wall, FLEET_USD_HOUR), config=config):
        raise ValueError("Summary does not match the trace")
    return jobs

def checked(name):
    marker = out / (name + ".done.json")
    if not marker.exists():
        return None
    record = json.loads(marker.read_bytes())
    trace, summary = out / (name + ".jsonl"), out / (name + ".summary.json")
    if record != dict(run_id=run_id, trace=digest(trace.read_bytes()), summary=digest(summary.read_bytes())):
        raise ValueError(f"Damaged or incompatible {name} checkpoint. Restore it or choose a new run.")
    return validate(trace, json.loads(summary.read_bytes()), protocol[name])

pending = [name for name in cases if checked(name) is None]
pilot_path = out / "pilot.json"
pilot = json.loads(pilot_path.read_bytes()) if pilot_path.exists() else None
pilot_configs = {name[3:]: dict(protocol[name], pairs=PILOT_PAIRS) for name in cases[:len(grid)]}
if pilot is not None:
    if (pilot["run_id"] != run_id or set(pilot["samples"]) != set(pilot_configs)
            or any(stats["config"] != pilot_configs[k] or not 0 < stats["wall_s"] < math.inf
                   for k, stats in pilot["samples"].items())):
        raise ValueError("Invalid pilot. Restore the original pilot or use a new RUN_NAME.")
if len(pending) < len(cases) and pilot is None:
    raise FileNotFoundError("Original pilot is missing for measured traces.")
if pilot is not None and not (out / "environment.json").is_file():
    raise FileNotFoundError("Original measurement environment record missing.")
print("Validated", len(cases) - len(pending), "/", len(cases), "| pending", pending)
if REPORT_ONLY and pending:
    raise RuntimeError("Incomplete run. Resume on GPU with REPORT_ONLY disabled.")
need_server = bool(pending) and (pilot is None or RUN_FULL)
'''

GPU = r'''
import platform, subprocess

env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HOME=str(LOCAL / "hub"),
           VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONUNBUFFERED="1",
           TOKENIZERS_PARALLELISM="false", NO_PROXY="127.0.0.1,localhost")
for key in ("PYTHONPATH", "VIRTUAL_ENV", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    env.pop(key, None)

def command(*args, capture=False, timeout=1800):
    result = subprocess.run(list(map(str, args)), env=env, text=True, check=True,
                            stdout=subprocess.PIPE if capture else None, timeout=timeout)
    return result.stdout.strip() if capture else None

if need_server and not smoke:
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Choose a T4 or L4 GPU runtime and run all cells.")
    device = command("nvidia-smi", "--format=csv,noheader,nounits",
                     "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free",
                     capture=True).splitlines()[0]
    gpu, driver, capability, total, free = [s.strip() for s in device.split(",")]
    ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
    print("GPU, driver, capability, total and free MiB", device, "| available RAM GiB", round(ram, 2))
    if float(capability) < 7.5 or int(free) < .7 * int(total) or ram < 4:
        raise RuntimeError("Use a fresh GPU runtime with compute capability >=7.5, free GPU memory and host RAM.")
    venv = LOCAL / ("vllm-" + VLLM + "-cu129")
    python, server = venv / "bin/python", venv / "bin/vllm"
    uv = LOCAL / "bootstrap/bin/uv"
    if not server.is_file() and shutil.disk_usage(LOCAL).free < 15 * 2**30:
        raise RuntimeError("Allow about 15 GiB of free temporary disk for a fresh setup.")
    if not uv.exists():
        command(sys.executable, "-m", "pip", "install", "--target", LOCAL / "bootstrap",
                "--no-deps", "uv==0.11.0")
    if not python.is_file():
        command(uv, "venv", "--python", "3.12", "--managed-python", venv)
    print("Installing isolated CUDA 12.9 wheels. The first setup can take several minutes.", flush=True)
    command(uv, "pip", "install", "--python", python, "--torch-backend=cu129",
            "vllm==" + VLLM, "transformers==5.16.1", "huggingface-hub==1.31.0")
    env["PATH"] = str(venv / "bin") + os.pathsep + env["PATH"]
    versions = json.loads(command(python, "-c", """
import sys, json, numpy, torch, transformers, vllm, huggingface_hub
if not torch.cuda.is_available() or torch.version.cuda != "12.9":
    raise RuntimeError("CUDA 12.9 runtime unavailable. Check the host GPU driver.")
torch.ones(1, device="cuda", dtype=torch.float16).add_(1)
torch.cuda.synchronize()
print(json.dumps(dict(torch=str(torch.__version__), cuda=torch.version.cuda,
    numpy=numpy.__version__, vllm=vllm.__version__, transformers=transformers.__version__,
    hub=huggingface_hub.__version__, python=sys.version.split()[0])))
""", capture=True).splitlines()[-1])
    if versions["vllm"] != VLLM:
        raise RuntimeError("Wrong vLLM build")
    print("Child environment", versions)
    pin("environment.json", dict(gpu=gpu, driver=driver, capability=capability, versions=versions))
    model_dir = LOCAL / "models" / REV
    print("Checking pinned Qwen files in", model_dir, flush=True)
    command(python, "-c", """
from pathlib import Path
from hashlib import sha1, sha256
from huggingface_hub import snapshot_download
import sys
repo, revision, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
blobs = {
    "config.json": "141506237b9022c4ab3e01734cfafb9310b57d2d",
    "generation_config.json": "cbbb3133034e192527e5321b4c679154e4819ab8",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "ba7e4c5637b9732dadcd66286ce48334e8b31e9e",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}
wanted = [*blobs, "model.safetensors"]
if not all((dest / name).is_file() for name in wanted):
    snapshot_download(repo, revision=revision, token=False, local_dir=dest,
                      allow_patterns=wanted, max_workers=3)
for name, expected in blobs.items():
    data = (dest / name).read_bytes()
    if sha1(f"blob {len(data)}".encode() + bytes(1) + data).hexdigest() != expected:
        raise RuntimeError("Invalid cached file " + name + ". Reconnect to a fresh runtime.")
weights = dest / "model.safetensors"
checksum = sha256()
with weights.open("rb") as f:
    while chunk := f.read(8 << 20):
        checksum.update(chunk)
if weights.stat().st_size != 988097824 or checksum.hexdigest() != "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342":
    raise RuntimeError("Weight checksum mismatch. Reconnect to a fresh runtime.")
print("Verified model.safetensors", checksum.hexdigest())
""", MODEL, REV, model_dir)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
elif need_server:
    pin("environment.json", dict(backend="offline-mock", python=platform.python_version()))
else:
    print("Reuse saved results. No GPU setup, installation or download.")
print("INPUTS_READY", json.loads((out / "environment.json").read_bytes()))
'''

RUN = r'''
import contextlib, io, signal, socket
from unittest.mock import patch
from urllib.request import urlopen

def fixture(request, timeout):
    # Exact OpenAI-style response shape for the offline notebook test only.
    body = json.loads(request.data)
    pair = body["seed"] // 2
    value = 1000 + pair if body["seed"] % 2 == 0 else 100 + (157 * pair + 83) % 900
    choices = [dict(index=i, text=str(value), finish_reason="stop") for i in range(GROUP_SIZE)]
    return io.BytesIO(encode(dict(choices=choices, usage=dict(prompt_tokens=80, completion_tokens=12))))

@contextlib.contextmanager
def loopback():
    if smoke:
        with patch.object(serve, "urlopen", fixture):
            print("SERVER_READY • offline mock, no network")
            yield "http://127.0.0.1:8000/v1"
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log = workspace / "server.log"
    args = [str(server), "serve", str(model_dir), "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", MODEL, *flags]
    print("Starting local server. Log", log, flush=True)
    with log.open("w") as f:
        proc = subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        for attempt in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited with status {proc.returncode}. Check the log below.")
            try:
                with urlopen(base + "/health", timeout=2) as response:
                    healthy = response.status == 200
                with urlopen(base + "/v1/models", timeout=2) as response:
                    if healthy and MODEL in {row["id"] for row in json.load(response)["data"]}:
                        break
            except OSError:
                pass
            if attempt % 10 == 0:
                print("Waiting for vLLM", attempt + 1, "/", 180, flush=True)
            time.sleep(3)
        else:
            raise TimeoutError("Server readiness timeout. Use a fresh GPU session and inspect the log.")
        print("SERVER_READY", MODEL, "on loopback")
        yield base + "/v1"
    except BaseException:
        print(log.read_text(errors="replace")[-3000:])
        raise
    finally:
        # The server and its engine workers run in a dedicated process group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=15)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
        print("Local server stopped")

def capture(base, name, config):
    # Stage on local disk. The CLI uses hard links unsupported by some Drive mounts.
    path = Path(tempfile.mkdtemp(dir=workspace)) / "trace.jsonl"
    argv = ["--base-url", base, "--out", str(path)]
    for k, v in config.items():
        if v is not None and v is not False:
            argv.extend(["--" + k.replace("_", "-"), str(v)])
    output = io.StringIO()
    print("Measuring", name, "| pairs", config["pairs"], flush=True)
    # Report each unit below instead of flooding Colab with one line per group.
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
        serve.main(argv)
    summary = json.loads(output.getvalue())
    validate(path, summary, config)
    print(name, "| seconds", round(summary["wall_s"], 2), "| tokens/s", round(summary["tokens_per_s"], 2),
          "| A/B success", summary["A"]["accuracy"], summary["B"]["accuracy"], flush=True)
    return path.read_bytes(), summary

def forecast(record, todo, extra_setup):
    pace = {name: stats["wall_s"] / PILOT_PAIRS for name, stats in record["samples"].items()}
    remaining = sum(PAIRS * pace[name[3:]] for name in todo)
    measured = sum(json.loads((out / (name + ".summary.json")).read_bytes())["wall_s"]
                   for name in cases if name not in todo)
    projected = (record["through_pilot_s"] + extra_setup + measured + remaining) / 60
    print("First setup + warm-up (s)", round(record["setup_warmup_s"], 1),
          "| through first pilot (s)", round(record["through_pilot_s"], 1))
    print("Additional setup allowance (s)", round(extra_setup, 1),
          "| remaining capture estimate (min)", round(remaining / 60, 1))
    print("PILOT_READY • estimated GPU minutes including setup", round(projected, 1),
          "| advisory budget", BUDGET_MINUTES)
    print("Excludes final export, additional reconnects and sustained-load effects.")
    if projected > BUDGET_MINUTES:
        print("Estimate exceeds the target. The configured sample counts remain unchanged.")

def measure(record):
    todo = [name for name in cases if checked(name) is None]
    if not todo:
        print("All conditions verified. No measurements to repeat.")
        return True
    if REPORT_ONLY:
        raise RuntimeError("Incomplete traces. Resume with REPORT_ONLY disabled.")
    if record is not None and not RUN_FULL:
        forecast(record, todo, record["setup_warmup_s"])
        return False
    with loopback() as base:
        warm, stats = capture(base, "warm-up", dict(protocol[cases[0]], pairs=1))
        print("Warm-up example", json.loads(warm.splitlines()[0])["turns"][0][0])
        setup = time.monotonic() - started
        if record is None:
            samples = {label: capture(base, "pilot " + label, cfg)[1]
                       for label, cfg in pilot_configs.items()}
            record = dict(run_id=run_id, samples=samples, setup_warmup_s=setup,
                          through_pilot_s=time.monotonic() - started)
            publish(pilot_path, encode(record))
            # Pilot-only forecasts allow another setup to start the full run.
            forecast(record, todo, 0 if RUN_FULL else setup)
        else:
            forecast(record, todo, setup)
        if not RUN_FULL:
            return False
        for index, name in enumerate(todo, len(cases) - len(todo) + 1):
            data, summary = capture(base, name, protocol[name])
            publish(out / (name + ".jsonl"), data)
            publish(out / (name + ".summary.json"), encode(summary))
            publish(out / (name + ".done.json"),
                    encode(dict(run_id=run_id, trace=digest(data), summary=digest(encode(summary)))))
            checked(name)
            print("TRACE_READY", index, "/", len(cases), name, flush=True)
            if smoke and os.getenv("MOCK_INTERRUPT"):
                raise InterruptedError("Simulated runtime loss after one committed trace")
    return True

complete = measure(pilot)
if not complete:
    print("Pilot saved to", pilot_path, "| Set RUN_FULL to True and run all cells to measure.")
'''

REPORT = r'''
results = {}
members = {"plan.json": (out / "plan.json").read_bytes(),
           "pilot.json": pilot_path.read_bytes(),
           "environment.json": (out / "environment.json").read_bytes()}
capture_s = 0
for name in cases:
    jobs = checked(name)
    if jobs is None:
        raise RuntimeError("Missing committed trace for " + name)
    for suffix in (".jsonl", ".summary.json", ".done.json"):
        members[name + suffix] = (out / (name + suffix)).read_bytes()
    workers = protocol[name]["concurrency"]
    results[name] = [schedule.audit(jobs, mode, workers, **plan["replay"]) for mode in schedule.MODES]
    stats = json.loads(members[name + ".summary.json"])
    capture_s += stats["wall_s"]
    print(name, "| tokens/s", round(stats["tokens_per_s"], 1), "| p95 ms A / B",
          round(stats["A"]["p95_ms"], 1), "/", round(stats["B"]["p95_ms"], 1))
    for row in results[name]:
        print("  ", row["mode"], "| admitted", row["admitted"], "| discarded", row["dropped"],
              "| virtual ms", round(row["virtual_ms"], 1))
print("Recorded capture seconds across both blocks", round(capture_s, 2))
members["replay.json"] = encode(dict(run_id=run_id, results=results, capture_s=capture_s, semantics=
    "Fixed-duration admission simulation. One hypothetical update per admitted group. No training."))
members.update({"laglens/" + name: text.encode() for name, text in files.items()})
archive = out / "evidence.zip"
if not archive.exists():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, content in members.items():
            bundle.writestr(name, content)
    publish(archive, payload.getvalue())
with zipfile.ZipFile(archive) as bundle:
    if (bundle.testzip() or sorted(bundle.namelist()) != sorted(members)
            or any(bundle.read(k) != value for k, value in members.items())):
        raise ValueError("Archive differs from recorded evidence. Restore the original or move the damaged ZIP aside.")
publish(out / "replay.json", members["replay.json"])
print("EVIDENCE_READY", archive, archive.stat().st_size, "bytes")
print("Elapsed seconds for this invocation", round(time.monotonic() - started, 1))
'''


def build():
    files = {name: (ROOT / "laglens" / name).read_text() for name in FILES}
    data = json.dumps(files, separators=(",", ":")).encode()
    hashes = {name: sha256(text.encode()).hexdigest() for name, text in files.items()}
    payload = textwrap.wrap(base64.b64encode(zlib.compress(data, 9)).decode(), width=112)
    source = (BUNDLE.replace("__SOURCE__", sha256(data).hexdigest())
              .replace("__HASHES__", json.dumps(hashes, indent=4))
              .replace("__PAYLOAD__", "\n".join('    "' + line + '"' for line in payload)))
    cells = []

    def cell(name, body, code=False):
        text = body.strip() + "\n"
        row = dict(id=name, cell_type="code" if code else "markdown",
                   metadata={}, source=text.splitlines(keepends=True))
        if code:
            compile(text, name, "exec")
            row.update(execution_count=None, outputs=[])
        cells.append(row)

    cell("welcome", """
# LagLens · Which rollouts survive a slow tool?

A parcel lookup takes two turns. First ask for the correct parcel, then report the locker number.
Both lanes get the same requests. Does a delay outside the model change which groups a learner would admit?

**Run all** on a fresh T4 or L4 GPU and authorize Drive. This notebook runs independently of the training notebooks.
It measures a frozen checkpoint on a server bound only to this notebook's loopback interface.
It then replays measured durations under four **simulated** learner schedules. No policy weights change.

The default stops after a pilot. Review its estimate against the **one GPU-hour** allocation, including setup.
Set **RUN_FULL** to true and run all cells again for the full comparison. The hour is a planning target.
There is no automatic timeout or reduction in sample count.

Keep one writer per run name. To resume, run all again with the same settings and hardware.
A lost session can repeat setup, warm-up and an uncommitted condition. Use a new name to change settings.
Set **REPORT_ONLY** on CPU to rebuild a report after all 18 traces have been saved.
""")
    cell("settings", CONFIG, True)
    cell("verify-info", """
## 1 · Verify the client and prior work
The embedded package requires no checkout. A and B share each parcel ID and sampling seeds.
We randomize which lane is submitted first. At each concurrency (2, 6 and 12 groups), measure zero delay,
250 ms on A and 250 ms on B. Repeat the nine conditions in reverse order to balance early and late positions.
Seeds 11 and 29 vary the dispatch order between blocks. Parcel prompts and model sampling seeds stay fixed.
""")
    cell("package", source, True)
    cell("plan", CHECKS, True)
    cell("setup-info", """
## 2 · Start a separate Python environment
The [vLLM 0.32.0 GPU guide](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/)
lists T4 and L4. This setup uses CUDA 12.9 wheels, FP16, [Triton attention](https://docs.vllm.ai/en/v0.32.0/design/attention_backends/)
and eager execution. Model and tokenizer checksums pin the [Qwen2.5-0.5B base checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B/commit/060db6499f32faf8b98477b0a26969ef7d8b9987).
The local environment and roughly 1 GB of weights are temporary. Budget about 15 GiB of free local disk
for setup. The small evidence bundle goes to Drive. Check your Drive quota separately.

If setup fails, check GPU selection, driver support for CUDA 12.9 and available disk. Use a fresh session
after a failed wheel installation or a model checksum error. A CPU report only needs the saved files.
""")
    cell("runtime", GPU, True)
    cell("capture-info", """
## 3 · Measure throughput at three loads
After a one-pair warm-up, the first run measures 12 pairs for each of nine settings.
**PILOT_READY** estimates full capture time from seconds per pair at each setting.
Pilot-only forecasts count another setup and warm-up at the first observed cost. Downloads and startup
can be faster on a warm VM. The pilot and warm-up are excluded from the comparison.

With **RUN_FULL** enabled, expect 18 **TRACE_READY** markers across a complete study.
Each unit has 48 pairs, two lanes and four attempts per group. Together they cover 6,912 rollouts
and at most 165,888 generated tokens. The server stops after each invocation.
Look for successful calls and comparable output lengths before interpreting the latency gap.
If the model misses every lookup, this is only a systems timing exercise.
""")
    cell("capture", RUN, True)
    cell("report-info", """
## 4 · Compare admission and save the evidence
Compare A and B admissions under a lag cutoff, unrestricted completion order, bounded dispatch order
and synchronous service. Replay uses the measured concurrency for each trace. Each virtual update takes
100 ms by default. Durations are held fixed even if
a different schedule would affect server batching. These simulated times cannot establish a hardware speedup.

The archive contains measured traces, raw responses, settings, environment details, the client, the simulator
and the replay report. Check that **evidence.zip** is visible on Drive before ending the session.
""")
    cell("evidence", "import zipfile\nif complete:\n" + textwrap.indent(REPORT.strip(), "    "), True)
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        "kernelspec": dict(display_name="Python 3", language="python", name="python3"),
        "colab": dict(name=TARGET.name, provenance=[]), "accelerator": "GPU",
    })


def smoke_test(notebook, folder):
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    guard = """import sys
def no_network(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'subprocess.Popen'):
        raise RuntimeError('Offline smoke blocked ' + event)
sys.addaudithook(no_network)
"""

    def run(expected, failure=False, **settings):
        result = subprocess.run([sys.executable, "-"], text=True, input=guard + code,
                                capture_output=True, timeout=30,
                                env=dict(os.environ, LAGLENS_SERVING_SMOKE=str(folder), **settings))
        if bool(result.returncode) != failure or expected not in result.stdout + result.stderr:
            raise RuntimeError(result.stdout + result.stderr)
        print("Checked", expected)
        return result.stdout

    run_dir = folder / "mock-drive" / "slow-tool-02"
    run("PILOT_READY")
    if any(run_dir.glob("*.done.json")) or (run_dir / "evidence.zip").exists():
        raise RuntimeError("Pilot must stop before any measured cases")
    if "SERVER_READY" in run("PILOT_READY"):
        raise RuntimeError("Saved pilot should be reusable")
    run("Simulated runtime loss", failure=True, MOCK_FULL="1", MOCK_INTERRUPT="1")
    run("Incomplete run", failure=True, MOCK_REPORT="1")
    output = run("EVIDENCE_READY", MOCK_FULL="1")
    if output.count("TRACE_READY") != 17:
        raise RuntimeError("Expected exactly seventeen remaining conditions")
    plan = json.loads((run_dir / "plan.json").read_bytes())
    order = [key[3:] for key in plan["order"]]
    results = json.loads((run_dir / "replay.json").read_bytes())["results"]
    if (len(set(order)) != 9 or order[:9] != order[9:][::-1] or len(results) != 18
            or any(len(replays) != 4 for replays in results.values())):
        raise RuntimeError("Missing or unbalanced comparison")
    run("All conditions verified", MOCK_REPORT="1")
    trace = run_dir / "b1-c02-slow-A.jsonl"
    original = trace.read_bytes()
    trace.write_bytes(original[:-20])
    run("Damaged or incompatible", failure=True)
    trace.write_bytes(original)
    (run_dir / "plan.json").write_text("{}")
    run("Identity mismatch", failure=True)
    print("OFFLINE_SMOKE_OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run exact saved cells on mocked HTTP offline")
    args = parser.parse_args()
    expected = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if args.check or args.smoke:
        if TARGET.read_text() != expected:
            raise SystemExit("Rebuild with python tools/build_serving.py")
    else:
        TARGET.parent.mkdir(exist_ok=True)
        TARGET.write_text(expected)
    print(TARGET)
    if args.smoke:
        with tempfile.TemporaryDirectory() as folder:
            smoke_test(json.loads(TARGET.read_bytes()), Path(folder))


if __name__ == "__main__":
    main()
