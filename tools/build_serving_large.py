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
TARGET = ROOT / "notebooks" / "05_Serving.ipynb"
FILES = ("__init__.py", "serve.py", "schedule.py")

CONFIG = r'''
from pathlib import Path
import os, re, sys, time

RUN_NAME = "qwen3-4b-01"  # @param {type:"string"}
RUN_FULL = False  # @param {type:"boolean"}
REPORT_ONLY = False  # @param {type:"boolean"}
BUDGET_MINUTES = 180  # Cumulative, including setup, with time reserved for shutdown.
DTYPE = "half"  # @param ["half", "bfloat16"]
PAIRS, PILOT_PAIRS, GROUP_SIZE = 256, 12, 4
CONCURRENCY = [2, 6, 12]
ORDER_SEEDS = [11, 29]
DELAY_MS, STEP_MS, CAP = 250, 100, 3
FLEET_USD_HOUR = None  # Optional hourly price for the whole serving allocation.
ROOT = Path("/content/drive/MyDrive/LagLens/v3/05_Serving")
LOCAL = Path("/content/laglens-serving-v3")
VERSION = "3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
VLLM = "0.32.0"

started = time.monotonic()
print("LagLens 05 · Qwen3-4B Serving", VERSION, "| Kernel Python", sys.version.split()[0])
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
if DTYPE not in ("half", "bfloat16") or not 0 < BUDGET_MINUTES <= 180:
    raise ValueError("Use half or bfloat16 and a budget of at most 180 minutes.")
flags = ["--dtype", DTYPE, "--max-model-len", "512", "--generation-config", "vllm",
         "--max-num-seqs", "16", "--max-num-batched-tokens", "1024",
         "--kv-cache-memory-bytes", str(1536 * 2**20), "--load-format", "safetensors",
         "--safetensors-load-strategy", "lazy",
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
        if (row["parcel"] != str(1000 + row["id"] // 2)
                or row["tokens"] > 2 * 12 * GROUP_SIZE
                or row["delay_ms"] != config["delay_" + row["lane"].lower() + "_ms"]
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
import platform, subprocess, textwrap

env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HOME=str(LOCAL / "hub"),
           VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONUNBUFFERED="1",
           TOKENIZERS_PARALLELISM="false", NO_PROXY="127.0.0.1,localhost")
for key in ("PYTHONPATH", "VIRTUAL_ENV", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    env.pop(key, None)

class BudgetPause(Exception):
    pass

budget_path = out / "budget.json"
ledger = json.loads(budget_path.read_bytes()) if budget_path.exists() else dict(run_id=run_id, used_s=0)
if ledger["run_id"] != run_id or not 0 <= ledger["used_s"] < math.inf:
    raise ValueError("Time ledger mismatch. Restore the original record.")
if pilot is not None and not budget_path.exists():
    raise ValueError("Time ledger is missing. Restore it before resuming.")
previous = ledger["used_s"]

def used():
    return previous + time.monotonic() - started

def available():
    # Leave time for worker shutdown and publishing completed records.
    return 60 * BUDGET_MINUTES - used() - 90

def debit(reserve=0):
    if need_server:
        publish(budget_path, encode(dict(run_id=run_id, used_s=used() + reserve)))

def timeout_for(limit):
    # Charge an in-flight stage up front. A clean return reconciles to actual time.
    seconds = min(limit, available())
    if seconds < 1:
        raise BudgetPause("No time left for another GPU stage.")
    debit(seconds)
    return max(.1, min(seconds, available()))

def command(*args, capture=False, timeout=1800):
    if len(args) >= 3 and args[1] == "-c":
        args = (*args[:2], textwrap.dedent(args[2]), *args[3:])
    try:
        result = subprocess.run(list(map(str, args)), env=env, text=True, check=True,
                                stdout=subprocess.PIPE if capture else None, timeout=timeout_for(timeout))
    except subprocess.TimeoutExpired as exc:
        raise BudgetPause("Environment setup timed out. Check the saved budget before retrying.") from exc
    finally:
        debit()
    return result.stdout.strip() if capture else None

print("Previous active minutes", round(previous / 60, 2), "| total limit", BUDGET_MINUTES)
if need_server and available() < 10:
    raise BudgetPause("GPU allowance exhausted. Saved traces are retained.")
if need_server and not smoke:
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Choose a T4 or L4 GPU runtime and run all cells.")
    device = command("nvidia-smi", "--format=csv,noheader,nounits",
                     "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free",
                     capture=True, timeout=15).splitlines()[0]
    gpu, driver, capability, total, free = [s.strip() for s in device.split(",")]
    ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
    print("GPU, driver, capability, total and free MiB", device, "| available RAM GiB", round(ram, 2))
    if DTYPE == "bfloat16" and float(capability) < 8.0:
        raise RuntimeError("T4 requires half. Select half and use a fresh run name, or resume BF16 on L4.")
    if float(capability) < 7.5 or int(free) < 12800 or ram < 5:
        raise RuntimeError("Use a clean T4/L4 runtime with 12.5 GiB free GPU and 5 GiB available host RAM.")
    print("Serving precision", DTYPE, "| 7.49 GiB weights + 1.5 GiB KV pool, plus runtime overhead")
    venv = LOCAL / ("vllm-" + VLLM + "-cu129")
    python, server = venv / "bin/python", venv / "bin/vllm"
    uv = LOCAL / "bootstrap/bin/uv"
    model_dir = LOCAL / "models" / REV
    needed = 2 + (0 if server.is_file() else 16)
    if not all((model_dir / f"model-{i:05d}-of-00003.safetensors").exists() for i in range(1, 4)):
        needed += 10
    if shutil.disk_usage(LOCAL).free < needed * 2**30:
        raise RuntimeError(f"Allow about {needed} GiB of free local disk for this setup.")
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
if sys.argv[1] == "bfloat16" and not torch.cuda.is_bf16_supported():
    raise RuntimeError("Native BF16 unavailable. Use half on T4.")
torch.ones(1, device="cuda", dtype=getattr(torch, sys.argv[1])).add_(1)
torch.cuda.synchronize()
print(json.dumps(dict(torch=str(torch.__version__), cuda=torch.version.cuda,
    numpy=numpy.__version__, vllm=vllm.__version__, transformers=transformers.__version__,
    hub=huggingface_hub.__version__, python=sys.version.split()[0])))
""", DTYPE, capture=True).splitlines()[-1])
    if versions["vllm"] != VLLM:
        raise RuntimeError("Wrong vLLM build")
    print("Child environment", versions)
    pin("environment.json", dict(gpu=gpu, driver=driver, capability=capability, versions=versions))
    print("Checking pinned Qwen files in", model_dir, flush=True)
    command(python, "-c", """
from pathlib import Path
from hashlib import sha1, sha256
from huggingface_hub import snapshot_download
import sys
repo, revision, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
blobs = {
    "config.json": "6988f134db143052042f2bd6e0c897bc6a605189",
    "generation_config.json": "432531a002c181a19de338313d2375e9d7494d7e",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "model.safetensors.index.json": "4747b0297d3109f14db49886972e3369c9a00b2a",
    "tokenizer_config.json": "51c1be0d9192e7f6e6596de71d0f07d58fbc32ac",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}
large = {
    "model-00001-of-00003.safetensors": (3957900840, "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"),
    "model-00002-of-00003.safetensors": (3987450520, "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"),
    "model-00003-of-00003.safetensors": (99630640, "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
}
wanted = [*blobs, *large]
if not all((dest / name).is_file() for name in wanted):
    snapshot_download(repo, revision=revision, token=False, local_dir=dest,
                      allow_patterns=wanted, max_workers=1)
for name, expected in blobs.items():
    data = (dest / name).read_bytes()
    if sha1(f"blob {len(data)}".encode() + bytes(1) + data).hexdigest() != expected:
        raise RuntimeError("Invalid cached file " + name + ". Reconnect to a fresh runtime.")
for name, (size, expected) in large.items():
    checksum = sha256()
    with (dest / name).open("rb") as f:
        while chunk := f.read(8 << 20):
            checksum.update(chunk)
    if (dest / name).stat().st_size != size or checksum.hexdigest() != expected:
        raise RuntimeError("Checksum mismatch in " + name + ". Reconnect to a fresh runtime.")
    print("Verified", name, size, "bytes", checksum.hexdigest())
import json
config = json.loads((dest / "config.json").read_bytes())
kv = 2 * 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"]
if kv != 147456 or config["max_position_embeddings"] < 512 or kv * 16 * 512 > 1536 * 2**20:
    raise RuntimeError("Incompatible context or KV sizing")
print("KV bytes per occupied token", kv)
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
    startup_end = time.monotonic() + timeout_for(600)
    print("Starting local server. Log", log, flush=True)
    with log.open("w") as f:
        proc = subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        for attempt in range(180):
            if time.monotonic() >= startup_end:
                raise BudgetPause("Server startup reached its time limit.")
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
    except BudgetPause:
        raise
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
    if smoke:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            serve.main(argv)
        summary = json.loads(output.getvalue())
    else:
        # Bound the entire batch as well as individual 120-second HTTP requests.
        # Terminating the client leaves no committed half-trace.
        try:
            result = subprocess.run([sys.executable, "-m", package.name + ".serve", *argv],
                                    cwd=workspace, env=env, capture_output=True, text=True,
                                    timeout=timeout_for(1800 if config["pairs"] == PAIRS else 300))
        except subprocess.TimeoutExpired as exc:
            raise BudgetPause(f"Time limit reached during {name}. This unit remains pending.") from exc
        if result.returncode:
            raise RuntimeError(f"Probe failed in {name}. " + result.stderr[-1800:])
        summary = json.loads(result.stdout)
    validate(path, summary, config)
    print(name, "| seconds", round(summary["wall_s"], 2), "| tokens/s", round(summary["tokens_per_s"], 2),
          "| A/B success", summary["A"]["accuracy"], summary["B"]["accuracy"], flush=True)
    return path.read_bytes(), summary

def forecast(record, todo, extra_setup):
    pace = {name: stats["wall_s"] / PILOT_PAIRS for name, stats in record["samples"].items()}
    remaining = sum(PAIRS * pace[name[3:]] for name in todo)
    projected = (used() + extra_setup + remaining + 90) / 60
    print("First setup + warm-up (s)", round(record["setup_warmup_s"], 1),
          "| through first pilot (s)", round(record["through_pilot_s"], 1))
    print("Additional setup allowance (s)", round(extra_setup, 1),
          "| remaining capture estimate (min)", round(remaining / 60, 1))
    print("PILOT_READY • estimated GPU minutes including setup", round(projected, 1),
          "| cumulative limit", BUDGET_MINUTES)
    print("Includes 90 seconds for shutdown. Extra reconnects and sustained-load effects can change the forecast.")
    if projected > BUDGET_MINUTES:
        print("Estimate exceeds the allowance. No sample counts will be reduced.")
    return projected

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
            projected = forecast(record, todo, 0 if RUN_FULL else setup)
        else:
            projected = forecast(record, todo, 0)
        if not RUN_FULL:
            return False
        if projected > BUDGET_MINUTES:
            raise BudgetPause("Projected remaining work exceeds the cumulative allowance.")
        for index, name in enumerate(todo, len(cases) - len(todo) + 1):
            estimate = PAIRS * record["samples"][name[3:]]["wall_s"] / PILOT_PAIRS
            if available() < 1.1 * estimate:
                raise BudgetPause(f"Insufficient remaining time for {name} with a 10% margin.")
            data, summary = capture(base, name, protocol[name])
            publish(out / (name + ".jsonl"), data)
            publish(out / (name + ".summary.json"), encode(summary))
            publish(out / (name + ".done.json"),
                    encode(dict(run_id=run_id, trace=digest(data), summary=digest(encode(summary)))))
            checked(name)
            debit()
            print("TRACE_READY", index, "/", len(cases), name, flush=True)
            if smoke and os.getenv("MOCK_INTERRUPT"):
                raise InterruptedError("Simulated runtime loss after one committed trace")
    return True

complete = False
if ready:
    try:
        complete = measure(pilot)
        if not complete:
            print("Pilot saved to", pilot_path, "| Set RUN_FULL to True and run all cells to measure.")
    except BudgetPause as exc:
        print("PAUSED", exc, "| committed traces retained in", out)
    finally:
        debit()
        if need_server:
            print("Active GPU-session minutes charged", round(used() / 60, 2))
'''

REPORT = r'''
results = {}
members = {"plan.json": (out / "plan.json").read_bytes(),
           "pilot.json": pilot_path.read_bytes(),
           "budget.json": budget_path.read_bytes(),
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
# 05 · How does queue pressure change which requests survive?

A parcel lookup takes two turns. First ask for the correct parcel, then report the locker number.
Both lanes get the same requests. Does a delay outside the model change which groups a learner would admit?

**Run all** on a fresh T4 or L4 GPU and authorize Drive. This notebook runs independently of the training notebooks.
It measures a frozen checkpoint on a server bound only to this notebook's loopback interface.
It then replays measured durations under four **simulated** learner schedules. No policy weights change.

The default runs a pilot on **Qwen3-4B-Instruct-2507**. Check the **PILOT_READY** estimate and response quality.
Set **RUN_FULL** to true and run all cells again if the plan fits the **three-hour limit**.
The notebook charges setup, pilot and measurements to the same run. A time ledger on Drive survives restarts.
A timed-out client or insufficient time for a complete trace yields **PAUSED**. It never shortens a trace.
The notebook cannot stop Colab billing or account for idle time between invocations. Disconnect when finished.

Keep one writer per run name. To resume, run all again with the same settings and hardware.
A lost session can repeat setup, warm-up and an uncommitted condition. Time is reserved for each operation
and reconciled when it finishes. A lost VM can leave the full reservation charged. A different experiment
needs a new name. The default output folder is MyDrive/LagLens/v3/05_Serving/qwen3-4b-01.
Set **REPORT_ONLY** on CPU to rebuild a report after all 18 traces have been saved.
""")
    cell("settings", CONFIG, True)
    cell("verify-info", """
## 1 · Verify the client and prior work
The embedded client uses two plain-text completions per attempt. A group of four attempts shares a first
request, then four follow-up prompts share one batched request. The model sees a few examples of the text
format. This probes latency with a fixed completion protocol, outside the model's chat template.
A and B share each parcel ID and sampling seeds.
We randomize which lane is submitted first. At each concurrency (2, 6 and 12 groups), measure zero delay,
250 ms on A and 250 ms on B. Repeat the nine conditions in reverse order to balance early and late positions.
Seeds 11 and 29 vary the dispatch order between blocks. Parcel prompts and model sampling seeds stay fixed.
""")
    cell("package", source, True)
    cell("plan", CHECKS, True)
    cell("setup-info", """
## 2 · Start a separate Python environment
The [vLLM 0.32.0 GPU guide](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/)
lists T4 and L4. The server uses CUDA 12.9 wheels, [Triton attention](https://docs.vllm.ai/en/v0.32.0/design/attention_backends/)
and eager execution. Use the default **half** on T4. L4 can also run **bfloat16** in a separate experiment.
Both occupy two bytes per weight. Changing precision can change sampled replies, so keep the same precision
across the two blocks. The [checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
stores 4,022,468,096 BF16 parameters. The notebook verifies three weight shards and the tokenizer.

The [model configuration](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/config.json)
gives 36 layers, eight key/value heads and 128 values per head. Keys and values together occupy
2 × 36 × 8 × 128 × 2 bytes, or **144 KiB per cached token**. The [server limits](https://docs.vllm.ai/en/v0.32.0/cli/serve/)
allow 16 scheduled sequences, 512 tokens per context and 1,024 tokens per iteration. At 512 tokens each,
16 sequences need 1.125 GiB of KV storage. We reserve 1.5 GiB. Up to 48 candidate sequences can queue.

Allow 12.5 GiB free GPU memory for 7.49 GiB of weights, the KV pool and estimated overhead.
Screen for 5 GiB available host RAM and 28 GiB free temporary disk on a fresh VM. The environment and
weights stay local. Only small traces and reports go to Drive. Check your Drive quota separately.

If setup fails, check GPU selection, driver support for CUDA 12.9 and available disk. Use a fresh session
after a failed wheel installation or a model checksum error. A CPU report only needs the saved files.
""")
    before, after = GPU.split('if need_server and available() < 10:', 1)
    setup = "if need_server and available() < 10:" + after
    cell("runtime", before + "ready = False\ntry:\n" + textwrap.indent(setup.strip(), "    ")
         + "\n    ready = True\nexcept BudgetPause as exc:\n    print('PAUSED', exc)\nfinally:\n    debit()", True)
    cell("capture-info", """
## 3 · Measure throughput at three loads
After a one-pair warm-up, the first run measures 12 pairs for each of nine settings.
**PILOT_READY** estimates full capture time from seconds per pair at each setting.
Pilot-only forecasts count another setup and warm-up at the first observed cost. Downloads and startup
can be faster on a warm VM. The pilot and warm-up are excluded from the comparison.

With **RUN_FULL** enabled, expect 18 **TRACE_READY** markers across a complete study.
Each unit has 256 pairs, two lanes and four attempts per group. Together they cover 36,864 rollouts.
Two turns with a 12-token output cap per turn give a ceiling of 884,736 generated tokens. Pilot rollouts
are separate. Each trace records actual prompt and completion counts. The server stops after each invocation.
A forecast above the limit pauses the comparison. Each later trace needs a 10% timing margin and a
90-second shutdown reserve. A failed or interrupted run can resume only while time remains.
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
    import ast
    runtime = next("".join(cell["source"]) for cell in notebook["cells"] if cell["id"] == "runtime")
    scripts = [node.args[2].value for node in ast.walk(ast.parse(runtime))
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "command" and len(node.args) > 2
               and isinstance(node.args[1], ast.Constant) and node.args[1].value == "-c"]
    if len(scripts) != 2:
        raise RuntimeError("Expected a CUDA check and a model check")
    for script in scripts:
        compile(textwrap.dedent(script), "GPU child", "exec")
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

    run_dir = folder / "mock-drive" / "qwen3-4b-01"
    run("PILOT_READY")
    if any(run_dir.glob("*.done.json")) or (run_dir / "evidence.zip").exists():
        raise RuntimeError("Pilot must stop before any measured cases")
    if "SERVER_READY" in run("PILOT_READY"):
        raise RuntimeError("Saved pilot should be reusable")
    ledger = run_dir / "budget.json"
    saved = ledger.read_bytes()
    ledger.write_text(json.dumps(dict(json.loads(saved), used_s=10800)))
    paused = run("PAUSED", MOCK_FULL="1")
    if "SERVER_READY" in paused or any(run_dir.glob("*.done.json")):
        raise RuntimeError("Exhausted time ledger must prevent further measurements")
    ledger.write_bytes(saved)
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
            raise SystemExit("Rebuild with python tools/build_serving_large.py")
    else:
        TARGET.parent.mkdir(exist_ok=True)
        TARGET.write_text(expected)
    print(TARGET)
    if args.smoke:
        with tempfile.TemporaryDirectory() as folder:
            smoke_test(json.loads(TARGET.read_bytes()), Path(folder))


if __name__ == "__main__":
    main()
