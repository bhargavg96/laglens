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

PROBE = r'''
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from .serve import dispatch_lanes, summarize


def complete(base, model, prompt, seed):
    request = Request(base + "/completions", headers={"Content-Type": "application/json"},
                      data=json.dumps(dict(model=model, prompt=prompt, seed=seed, n=1, max_tokens=12,
                                           temperature=0.0, stop=["\n"], stream=False)).encode())
    with urlopen(request, timeout=120) as response:
        data = json.load(response)
    choice, = data["choices"]
    counts = data["usage"]
    prompt, generated = counts["prompt_tokens"], counts["completion_tokens"]
    if (choice["index"] != 0 or choice["finish_reason"] not in ("length", "stop")
            or not isinstance(choice["text"], str) or type(prompt) != int or prompt <= 0
            or type(generated) != int or not 1 <= generated <= 12):
        raise ValueError("Invalid response from completion server")
    return dict(text=choice["text"], finish_reason=choice["finish_reason"],
                prompt_tokens=prompt, tokens=generated)


def matches(turn, expected):
    return turn["finish_reason"] == "stop" and turn["text"].strip() == expected


def sample(base, model, item, delay):
    key, value = str(1000 + item), str(100 + (157 * item + 83) % 900)
    prompt = ("Find the locker number for the given parcel. Copy the parcel ID "
              "after LOOKUP and the returned number after ANSWER.\n"
              "PARCEL 507\nLOOKUP 507\nRESULT 339\nANSWER 339\n"
              "PARCEL 612\nLOOKUP 612\nRESULT 218\nANSWER 218\n"
              f"PARCEL {key}\nLOOKUP")
    call = complete(base, model, prompt, 2 * item)
    ok = matches(call, key)
    time.sleep(delay / 1000)
    followup = f"{prompt} {call['text'].strip()}\nRESULT {value if ok else 'MISS'}\nANSWER"
    answer = complete(base, model, followup, 2 * item + 1)
    return dict(parcel=key, locker=value, call=call, answer=answer, reward=int(ok and matches(answer, value)))


def run(base, config, path):
    workers, size = config["concurrency"], config["group_size"]

    def group(index, lane):
        delay = config["delay_" + lane.lower() + "_ms"]
        start = time.perf_counter()
        futures = [pool.submit(sample, base, config["model"], index // 2 * size + i, delay)
                   for i in range(size)]
        attempts = [job.result() for job in futures]
        turns = [attempt[key] for attempt in attempts for key in ("call", "answer")]
        return dict(id=index, lane=lane, duration_ms=(time.perf_counter() - start) * 1000,
                    delay_ms=delay, tokens=sum(t["tokens"] for t in turns),
                    prompt_tokens=sum(t["prompt_tokens"] for t in turns),
                    rewards=[a["reward"] for a in attempts], attempts=attempts)

    lanes = dispatch_lanes(config["pairs"], config["order_seed"], config["fixed_order"])
    start = time.perf_counter()
    with ThreadPoolExecutor(size * workers) as pool, ThreadPoolExecutor(workers) as groups:
        futures = [groups.submit(group, i, lane) for i, lane in enumerate(lanes)]
        rows = [job.result() for job in futures]
    summary = summarize(rows, time.perf_counter() - start, config["fleet_usd_hour"])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return dict(summary, config=config)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], json.loads(sys.argv[2]), Path(sys.argv[3]))))
'''

CONFIG = r'''
from pathlib import Path
import os, re, sys, time

RUN_NAME = "qwen3-4b-01"  # @param {type:"string"}
RUN_FULL = False  # @param {type:"boolean"}
REPORT_ONLY = False  # @param {type:"boolean"}
BUDGET_MINUTES = 180  # One shared active-time allowance for both serving stacks.
PAIRS, PILOT_PAIRS, GROUP_SIZE = 64, 12, 4
CONCURRENCY = [2, 6, 12]
ORDER_SEEDS = [11, 29]
DELAY_MS, STEP_MS, CAP = 250, 100, 3
FLEET_USD_HOUR = None  # Optional hourly price for the whole serving allocation.
ROOT = Path("/content/drive/MyDrive/LagLens/v4/05_Serving")
LOCAL = Path("/content/laglens-serving-v4")
VERSION = "4.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
ENGINES = ["vllm", "sglang"]
# The CUDA 12.9 index lacks SGLang's torchao 0.9.0 and torchcodec 0.8.0.
# Use the exact CPython-compatible Linux wheels from PyPI for those two only.
EXTRA_WHEELS = {"vllm": [], "sglang": [
    "https://files.pythonhosted.org/packages/7d/fe/a24225d30775192a4c5d9cea3ecb95e6adc69d0a8b5ed98eb8e58d362344/torchao-0.9.0-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.manylinux_2_28_x86_64.whl#sha256=bc708910301a9f98344d43f3fe2aa6d5e1fab706d772b6df47ff05087d664145",
    "https://files.pythonhosted.org/packages/f6/fd/eec92c82545038a90ffd24e3626bb3a85f7d51577b04819c1c753d380a9b/torchcodec-0.8.0-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=2ec2e874dfb6fbf9bbeb792bea56317529636e78db175f56aad1e4efd6e12502",
]}
PINS = {
    "vllm": ["vllm==0.32.0", "torch==2.13.0", "transformers==5.16.1", "huggingface-hub==1.31.0"],
    "sglang": ["sglang==0.5.9", "sgl-kernel==0.3.21", "torch==2.9.1", "torchvision==0.24.1",
               "transformers==4.57.1", "huggingface-hub==0.36.0"],
}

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
if set(files) != {"__init__.py", "schedule.py", "serve.py", "benchmark.py"}:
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
    serve, schedule, benchmark = [importlib.import_module(package.name + "." + name)
                       for name in ("serve", "schedule", "benchmark")]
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
if not 0 < BUDGET_MINUTES <= 180:
    raise ValueError("Use a budget of at most 180 minutes.")
if FLEET_USD_HOUR is not None and not 0 <= FLEET_USD_HOUR < math.inf:
    raise ValueError("Expected an optional finite nonnegative hourly price.")
common = ["--dtype", "half", "--load-format", "safetensors", "--served-model-name", MODEL]
flags = {
    "vllm": common + ["--max-model-len", "512", "--generation-config", "vllm", "--seed", "11",
                      "--gpu-memory-utilization", "0.64", "--max-num-seqs", "16",
                      "--max-num-batched-tokens", "1024",
                      "--kv-cache-memory-bytes", str(10240 * 147456), "--safetensors-load-strategy", "lazy",
                      "--enforce-eager", "--attention-backend", "TRITON_ATTN", "--no-enable-prefix-caching"],
    "sglang": common + ["--context-length", "512", "--sampling-defaults", "openai", "--random-seed", "11",
                        "--mem-fraction-static", "0.64", "--max-running-requests", "16",
                        "--max-total-tokens", "10240",
                        "--chunked-prefill-size", "1024", "--disable-radix-cache", "--disable-cuda-graph",
                        "--attention-backend", "triton", "--sampling-backend", "pytorch"],
}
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
passes = [(engine, block) for block in (1, 2)
          for engine in (ENGINES if block == 1 else ENGINES[::-1])]
plan = dict(notebook=VERSION, source=source_hash, source_files=file_hashes, revision=REV,
            mode="offline-mock" if smoke else "live", launch=flags, pins=PINS, pypi_wheels=EXTRA_WHEELS, temperature=0,
            passes=[list(p) for p in passes], cases=protocol, order=cases, pilot_pairs=PILOT_PAIRS,
            replay=dict(step_ms=STEP_MS, cap=CAP))
run_id = digest(encode(plan))
if not (out / "plan.json").is_file() and any(out.glob("*/*.done.json")):
    raise ValueError("Missing plan for a committed run. Restore the run before continuing.")
pin("plan.json", plan)
print("Plan SHA-256", run_id)
total = len(cases) * len(ENGINES)
print(total, "units ×", PAIRS, "pairs × 2 lanes ×", GROUP_SIZE, "attempts =",
      total * PAIRS * 2 * GROUP_SIZE, "measured rollouts")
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
        attempts = row["attempts"]
        turns = [a[k] for a in attempts for k in ("call", "answer")]
        if (row["delay_ms"] != config["delay_" + row["lane"].lower() + "_ms"]
                or len(attempts) != GROUP_SIZE or row["rewards"] != [a["reward"] for a in attempts]
                or any(t["finish_reason"] not in ("stop", "length") or not 1 <= t["tokens"] <= 12
                       or t["prompt_tokens"] <= 0 for t in turns)
                or any(row[k] != sum(t[k] for t in turns) for k in ("tokens", "prompt_tokens"))):
            raise ValueError(f"Invalid group {row['id']}")
        for i, a in enumerate(attempts):
            item = row["id"] // 2 * GROUP_SIZE + i
            key, value = str(1000 + item), str(100 + (157 * item + 83) % 900)
            reward = int(benchmark.matches(a["call"], key) and benchmark.matches(a["answer"], value))
            if (a["parcel"], a["locker"], a["reward"]) != (key, value, reward):
                raise ValueError("Mismatched lookup or reward")
    wall = summary["wall_s"]
    if not math.isfinite(wall) or wall <= 0 or summary != dict(
            serve.summarize(rows, wall, FLEET_USD_HOUR), config=config):
        raise ValueError("Summary does not match the trace")
    return jobs

def checked(engine, name):
    folder = out / engine
    marker = folder / (name + ".done.json")
    if not marker.exists():
        return None
    record = json.loads(marker.read_bytes())
    trace, summary = folder / (name + ".jsonl"), folder / (name + ".summary.json")
    if record != dict(run_id=run_id, engine=engine, name=name,
                      trace=digest(trace.read_bytes()), summary=digest(summary.read_bytes())):
        raise ValueError(f"Damaged or incompatible {engine}/{name} checkpoint. Restore it or choose a new run.")
    return validate(trace, json.loads(summary.read_bytes()), protocol[name])

pilot_configs = {name[3:]: dict(protocol[name], pairs=PILOT_PAIRS) for name in cases[:len(grid)]}
pilots, pending, needed = {}, {}, []
for engine in ENGINES:
    folder = out / engine
    folder.mkdir(exist_ok=True)
    pending[engine] = [name for name in cases if checked(engine, name) is None]
    path = folder / "pilot.json"
    if path.exists():
        record = json.loads(path.read_bytes())
        if (record["run_id"] != run_id or record["engine"] != engine
                or set(record["samples"]) != set(pilot_configs) or not 0 < record["startup_s"] < math.inf
                or not 0 <= record["setup_s"] < math.inf
                or any(stats["config"] != pilot_configs[k] or not 0 < stats["wall_s"] < math.inf
                       for k, stats in record["samples"].items())):
            raise ValueError("Invalid pilot. Restore the original pilot or use a new RUN_NAME.")
        if not (folder / "environment.json").is_file() or not (out / "hardware.json").is_file():
            raise FileNotFoundError("Original hardware or environment record missing.")
        pilots[engine] = record
    elif len(pending[engine]) < len(cases):
        raise FileNotFoundError("Original pilot missing for measured traces.")
    print(engine, "validated", len(cases) - len(pending[engine]), "/", len(cases), "| pending", pending[engine])
    if pending[engine] and (engine not in pilots or RUN_FULL):
        needed.append(engine)
if REPORT_ONLY and any(pending.values()):
    raise RuntimeError("Incomplete run. Resume on GPU with REPORT_ONLY disabled.")
need_server = bool(needed)
'''

GPU = r'''
import platform, subprocess, textwrap

env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HOME=str(LOCAL / "hub"),
           VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONUNBUFFERED="1",
           PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false", NO_PROXY="127.0.0.1,localhost")
for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    env.pop(key, None)

class BudgetPause(Exception):
    pass

budget_path = out / "budget.json"
ledger = json.loads(budget_path.read_bytes()) if budget_path.exists() else dict(run_id=run_id, used_s=0)
if ledger["run_id"] != run_id or not 0 <= ledger["used_s"] < math.inf:
    raise ValueError("Time ledger mismatch. Restore the original record.")
if pilots and not budget_path.exists():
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
        raise RuntimeError("Choose an L4 GPU runtime and run all cells.")
    device = command("nvidia-smi", "--format=csv,noheader,nounits",
                     "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free",
                     capture=True, timeout=15)
    if "\n" in device:
        raise RuntimeError("Use one L4 for both servers.")
    gpu, driver, capability, total_mib, free = [s.strip() for s in device.split(",")]
    ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
    print("GPU, driver, capability, total and free MiB", device, "| available RAM GiB", round(ram, 2))
    if not re.search(r"\bL4\b", gpu) or capability != "8.9" or int(free) < 15360 or ram < 6:
        raise RuntimeError("Use a clean L4 runtime with 15 GiB free GPU and 6 GiB available host RAM.")
    pin("hardware.json", dict(gpu=gpu, driver=driver, capability=capability, memory_mib=total_mib))
    print("FP16 | 7.49 GiB weights + 1.41 GiB KV target, plus runtime overhead")
    uv = LOCAL / "bootstrap/bin/uv"
    model_dir = LOCAL / "models" / REV
    venvs = {e: LOCAL / (PINS[e][0].replace("==", "-") + "-cu129") for e in needed}
    space = 2 + 16 * sum(not (v / "bin/python").is_file() for v in venvs.values())
    if not all((model_dir / f"model-{i:05d}-of-00003.safetensors").exists() for i in range(1, 4)):
        space += 10
    if shutil.disk_usage(LOCAL).free < space * 2**30:
        raise RuntimeError(f"Allow about {space} GiB of free local disk for this setup.")
    if not uv.exists():
        command(sys.executable, "-m", "pip", "install", "--target", LOCAL / "bootstrap",
                "--no-deps", "uv==0.11.0")
    servers = {}
    for engine, venv in venvs.items():
        python = venv / "bin/python"
        if not python.is_file():
            command(uv, "venv", "--python", "3.12", "--managed-python", venv)
        print("Installing isolated CUDA 12.9 wheels for", engine, flush=True)
        command(uv, "pip", "install", "--python", python, "--torch-backend=cu129",
                *PINS[engine], *EXTRA_WHEELS[engine])
        command(uv, "pip", "check", "--python", python)
        versions = json.loads(command(python, "-c", """
import sys, json, torch, transformers, numpy
from importlib.metadata import version
if not torch.cuda.is_available() or torch.version.cuda != "12.9":
    raise RuntimeError("CUDA 12.9 runtime unavailable. Check the host GPU driver.")
torch.ones(1, device="cuda", dtype=torch.half).add_(1)
torch.cuda.synchronize()
versions = dict(cuda=torch.version.cuda, numpy=numpy.__version__, python=sys.version.split()[0])
for pin in sys.argv[1:]:
    name, expected = pin.split("==")
    versions[name] = version(name)
    if versions[name].split("+")[0] != expected:
        raise RuntimeError("Unexpected installed version for " + name)
print(json.dumps(versions))
""", *PINS[engine], capture=True).splitlines()[-1])
        print(engine, "child environment", versions)
        pin(engine + "/environment.json", versions)
        servers[engine] = ([str(venv / "bin/vllm"), "serve", str(model_dir)] if engine == "vllm"
                           else [str(python), "-m", "sglang.launch_server", "--model-path", str(model_dir)])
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
if kv != 147456 or config["max_position_embeddings"] < 512 or kv * 16 * 512 > 10240 * 147456:
    raise RuntimeError("Incompatible context or KV sizing")
print("KV bytes per occupied token", kv)
""", MODEL, REV, model_dir)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
elif need_server:
    pin("hardware.json", dict(backend="offline-mock"))
    for engine in needed:
        pin(engine + "/environment.json", dict(backend=engine, python=platform.python_version()))
else:
    print("Reuse saved results. No GPU setup, installation or download.")
print("INPUTS_READY", json.loads((out / "hardware.json").read_bytes()))
'''

RUN = r'''
import contextlib, io, signal, socket
from unittest.mock import patch
from urllib.request import urlopen

def fixture(request, timeout):
    # Exact OpenAI-style response shape for the offline notebook test only.
    body = json.loads(request.data)
    assert body["n"] == 1 and body["temperature"] == 0 and body["max_tokens"] == 12
    item = body["seed"] // 2
    value = 1000 + item if body["seed"] % 2 == 0 else 100 + (157 * item + 83) % 900
    assert f"PARCEL {1000 + item}\nLOOKUP" in body["prompt"]
    choices = [dict(index=0, text=str(value), finish_reason="stop")]
    return io.BytesIO(encode(dict(choices=choices, usage=dict(prompt_tokens=80, completion_tokens=3))))

@contextlib.contextmanager
def loopback(engine):
    if smoke:
        with patch.object(benchmark, "urlopen", fixture):
            print("SERVER_READY • offline mock", engine)
            yield "http://127.0.0.1:8000/v1"
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log = workspace / (engine + ".log")
    args = servers[engine] + ["--host", "127.0.0.1", "--port", str(port), *flags[engine]]
    child_env = dict(env, PATH=str(venvs[engine] / "bin") + os.pathsep + env["PATH"])
    startup_end = time.monotonic() + timeout_for(600)
    print("Starting local server. Log", log, flush=True)
    with log.open("w") as f:
        proc = subprocess.Popen(args, env=child_env, stdout=f, stderr=subprocess.STDOUT,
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
                print("Waiting for", engine, attempt + 1, "/", 180, flush=True)
            time.sleep(3)
        else:
            raise TimeoutError("Server readiness timeout. Use a fresh GPU session and inspect the log.")
        print("SERVER_READY", engine, MODEL, "on loopback")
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
        for _ in range(20):
            value = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                             "--format=csv,noheader,nounits"], timeout=5, text=True)
            if int(value.strip()) >= int(free) - 1024:
                break
            time.sleep(1)
        else:
            raise RuntimeError("GPU memory was not released. Resume in a fresh L4 session.")
        print(engine, "stopped. GPU memory released.")
        debit()

def capture(base, name, config):
    path = Path(tempfile.mkdtemp(dir=workspace)) / "trace.jsonl"
    print("Measuring", name, "| pairs", config["pairs"], flush=True)
    if smoke:
        summary = benchmark.run(base, config, path)
    else:
        argv = [base, json.dumps(config), str(path)]
        # Bound the entire batch as well as individual 120-second HTTP requests.
        # Terminating the client leaves no committed half-trace.
        try:
            result = subprocess.run([sys.executable, "-m", package.name + ".benchmark", *argv],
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

def estimate(engine, name):
    return PAIRS * pilots[engine]["samples"][name[3:]]["wall_s"] / PILOT_PAIRS

def forecast():
    projected = used() + 90
    for engine in ENGINES:
        todo = pending[engine]
        starts = len({name[:2] for name in todo})
        remaining = sum(estimate(engine, name) for name in todo)
        startup = pilots[engine]["startup_s"] * starts
        projected += remaining + startup
        print(engine, "| remaining capture min", round(remaining / 60, 1),
              "| starts", starts, "| estimated startup min", round(startup / 60, 1))
    if not RUN_FULL:
        setup = max(p["setup_s"] for p in pilots.values())
        print("Allow another setup of", round(setup / 60, 1), "min for the full invocation")
        projected += setup
    print("PILOT_READY • combined estimated minutes", round(projected / 60, 1),
          "| cumulative limit", BUDGET_MINUTES, "| 90 s reserved for shutdown")
    if projected > 60 * BUDGET_MINUTES:
        raise BudgetPause("Projected work exceeds the combined allowance. No sample counts reduced.")

@contextlib.contextmanager
def warmed(engine):
    start = time.monotonic()
    with loopback(engine) as base:
        data, stats = capture(base, engine + " warm-up", dict(protocol[cases[0]], pairs=1))
        print("Warm-up example", json.loads(data.splitlines()[0])["attempts"][0])
        yield base, time.monotonic() - start

def measure():
    if not any(pending.values()):
        print("All conditions verified. No measurements to repeat.")
        return True
    setup = time.monotonic() - started
    for engine in ENGINES:
        if engine in pilots:
            continue
        with warmed(engine) as (base, startup):
            samples = {k: capture(base, engine + " pilot " + k, cfg)[1] for k, cfg in pilot_configs.items()}
            pilots[engine] = dict(run_id=run_id, engine=engine, samples=samples,
                                  startup_s=startup, setup_s=setup)
            publish(out / engine / "pilot.json", encode(pilots[engine]))
            debit()
            print("PILOT_SAVED", engine, flush=True)
    forecast()
    if not RUN_FULL:
        return False
    for engine, block in passes:
        todo = [k for k in pending[engine] if k.startswith(f"b{block}-")]
        if not todo:
            continue
        if available() < pilots[engine]["startup_s"] + 1.1 * estimate(engine, todo[0]):
            raise BudgetPause(f"Insufficient time for another {engine} start and trace.")
        folder = out / engine
        with warmed(engine) as (base, _):
            for name in todo:
                if available() < 1.1 * estimate(engine, name):
                    raise BudgetPause(f"Insufficient remaining time for {name} with a 10% margin.")
                data, summary = capture(base, engine + " " + name, protocol[name])
                publish(folder / (name + ".jsonl"), data)
                publish(folder / (name + ".summary.json"), encode(summary))
                publish(folder / (name + ".done.json"),
                        encode(dict(run_id=run_id, engine=engine, name=name,
                                    trace=digest(data), summary=digest(encode(summary)))))
                checked(engine, name)
                pending[engine].remove(name)
                debit()
                index = total - sum(map(len, pending.values()))
                print("TRACE_READY", index, "/", total, engine, name, flush=True)
                if smoke and index == 10 and os.getenv("MOCK_INTERRUPT"):
                    raise InterruptedError("Simulated runtime loss during second server pass")
    return True

complete = False
if ready:
    try:
        complete = measure()
        if not complete:
            print("Pilots saved to", out, "| Set RUN_FULL to True and run all cells to measure.")
    except BudgetPause as exc:
        print("PAUSED", exc, "| committed traces retained in", out)
    finally:
        debit()
        if need_server:
            print("Active GPU-session minutes charged", round(used() / 60, 2))
'''

REPORT = r'''
members = {name: (out / name).read_bytes() for name in ("plan.json", "hardware.json", "budget.json")}
results, totals, paired = {}, {}, {name: {} for name in cases}
for engine in ENGINES:
    folder = out / engine
    for key in ("pilot.json", "environment.json"):
        members[engine + "/" + key] = (folder / key).read_bytes()
    results[engine] = {}
    rows = []
    elapsed = 0
    for name in cases:
        jobs = checked(engine, name)
        if jobs is None:
            raise RuntimeError("Missing committed trace for " + engine + "/" + name)
        key = engine + "/" + name
        for suffix in (".jsonl", ".summary.json", ".done.json"):
            members[key + suffix] = (folder / (name + suffix)).read_bytes()
        workers = protocol[name]["concurrency"]
        audits = [schedule.audit(jobs, mode, workers, **plan["replay"]) for mode in schedule.MODES]
        results[engine][name] = audits
        cutoff = next(row for row in audits if row["mode"] == "cutoff")
        stats = json.loads(members[key + ".summary.json"])
        elapsed += stats["wall_s"]
        rows.extend(json.loads(line) for line in members[key + ".jsonl"].splitlines())
        paired[name][engine] = dict(stats, cutoff_admitted=cutoff["admitted"])
    totals[engine] = serve.summarize(rows, elapsed, FLEET_USD_HOUR)
    totals[engine]["rollouts"] = len(rows) * GROUP_SIZE
    print(engine, "| aggregate capture rates and accuracy", totals[engine])

def compare(pair):
    v, s = pair["vllm"], pair["sglang"]
    return dict(tokens_s_ratio=s["tokens_per_s"] / v["tokens_per_s"],
                groups_s_ratio=s["groups_per_s"] / v["groups_per_s"],
                accuracy_delta_pp=50 * sum(s[l]["accuracy"] - v[l]["accuracy"] for l in "AB"),
                p95_delta_ms={l: s[l]["p95_ms"] - v[l]["p95_ms"] for l in "AB"})

print("Ratios SGLang / vLLM. Differences SGLang minus vLLM.")
for name, pair in paired.items():
    diff = pair["comparison"] = compare(pair)
    print(name, "| groups/s ratio", round(diff["groups_s_ratio"], 3),
          "| generated tokens/s ratio", round(diff["tokens_s_ratio"], 3),
          "| accuracy Δ pp", round(diff["accuracy_delta_pp"], 2),
          "| cutoff admitted vLLM", pair["vllm"]["cutoff_admitted"], "SGLang", pair["sglang"]["cutoff_admitted"])
print("Pooled comparison", compare(totals))
members["comparison.json"] = encode(dict(run_id=run_id, mode=plan["mode"], totals=totals,
    comparison=compare(totals), paired=paired, ratios="sglang / vllm", differences="sglang - vllm",
    scope="Capture windows only. Excludes pilots, setup, warm-up, Drive writes and shutdown."))
members["replay.json"] = encode(dict(run_id=run_id, mode=plan["mode"], results=results, semantics=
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
publish(out / "comparison.json", members["comparison.json"])
print("EVIDENCE_READY", archive, archive.stat().st_size, "bytes")
print("Elapsed seconds for this invocation", round(time.monotonic() - started, 1))
'''


def build():
    files = {name: (ROOT / "laglens" / name).read_text() for name in FILES}
    files["benchmark.py"] = PROBE.strip() + "\n"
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
# 05 · Can a serving engine change which examples reach the learner?

A parcel lookup takes two turns. Ask for the right parcel, then report its locker number.
A and B get the same parcels. A delay outside the model can make an otherwise useful group arrive
too late. Does the size of that effect change when **vLLM** and **SGLang** serve the same frozen checkpoint?

**Run all** on a clean **L4** GPU and authorize Drive. This notebook runs independently.
It starts one local server at a time on loopback, measures real requests and replays their timings
under four **simulated** learner schedules. The model weights stay fixed.

1. Keep **RUN_FULL** off for both pilots. Check their replies, accuracy and the combined **PILOT_READY** forecast.
2. Set **RUN_FULL** to true and run all cells again to measure if the forecast fits.
3. Wait for **EVIDENCE_READY** and save the single **evidence.zip** from MyDrive/LagLens/v4/05_Serving/qwen3-4b-01.
   **REPORT_ONLY** can rebuild the comparison on CPU after all 36 traces exist.

One **180-minute** active-time budget covers setup, both pilots, server starts and all captures.
**PAUSED** means the next operation cannot fit or a stage timed out. The notebook cannot stop Colab billing
or account for idle time between invocations. Disconnect when finished.

Use one writer per run name. Resume with the same settings, L4 and driver. A fresh VM can repeat installation,
warm-up, an unfinished pilot and an uncommitted trace. The ledger reserves time before each expensive stage
and reconciles to elapsed time on return. An abrupt VM loss may leave that reservation charged.
Use a new name for a different study.
""")
    cell("settings", CONFIG, True)
    cell("verify-info", """
## 1 · Verify the client and prior work
Each group has four distinct parcels. Each attempt makes two independent plain-text completions
with one choice per request, greedy decoding and a 12-token output limit per turn. A few examples show
the format. A wrong lookup still pays the delay and receives a second turn with a missing result.
The verifier checks both answers exactly. The timer ends when the last attempt in the group finishes.

Both stacks receive the same parcel IDs, prompts, tool logic and request seeds. Greedy decoding avoids
differences in how servers implement seeded random sampling. Different numerics can still change outputs.
This tests short tool interactions outside the chat template. It does not estimate stochastic policy quality.

At 2, 6 and 12 groups in flight, compare equal delays with a **250 ms** delay on A or B.
Seeds **11** and **29** randomize which lane enters first within each pair. Block two reverses the
nine conditions and the engine order. The full order is vLLM, SGLang, SGLang, vLLM, with one restart
per block per engine. Completed traces are validated before being skipped.
""")
    cell("package", source, True)
    cell("plan", CHECKS, True)
    cell("setup-info", """
## 2 · Prepare two isolated environments
Separate Python 3.12 environments keep the Colab kernel unchanged. The
[vLLM 0.32.0 GPU guide](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/),
[vLLM release requirements](https://github.com/vllm-project/vllm/blob/v0.32.0/requirements/cuda.txt)
and [SGLang 0.5.9 requirements](https://github.com/sgl-project/sglang/blob/v0.5.9/python/pyproject.toml)
cover the CUDA 12.9 builds. The [SGLang kernel build](https://github.com/sgl-project/sglang/blob/v0.5.9/sgl-kernel/CMakeLists.txt#L189-L190)
includes the L4 architecture. Both use eager execution, Triton attention, FP16 weights and disabled
prefix reuse. The [vLLM flags](https://docs.vllm.ai/en/v0.32.0/cli/serve/) and
[SGLang flags](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/server_args.py)
control different schedulers. The comparison applies to these installations, including their distinct
PyTorch and tokenizer libraries.

Both load the same [Qwen3-4B-Instruct-2507 checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554).
The notebook verifies all three weight shards and tokenizer files. The
[model configuration](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/config.json)
gives 36 layers, 8 key/value heads and 128 elements per head. Storing keys and values costs
2 × 36 × 8 × 128 × 2 bytes, or **144 KiB per cached token**. Each server targets a KV cache of
10,240 tokens (1.41 GiB), enough for 16 scheduled sequences of 512 tokens. Up to 48 requests can queue.

Allow 15 GiB free GPU memory for 7.49 GiB of weights, KV cache and overhead. Screen for 6 GiB available
host RAM and roughly 44 GiB free temporary disk on a fresh VM. Environments and weights stay local.
Check Drive quota separately. If a wheel install or checksum fails, reconnect to a fresh L4 session
with a driver compatible with CUDA 12.9. Read the server log excerpt if the health check fails.
""")
    before, after = GPU.split('if need_server and available() < 10:', 1)
    setup = "if need_server and available() < 10:" + after
    cell("runtime", before + "ready = False\ntry:\n" + textwrap.indent(setup.strip(), "    ")
         + "\n    ready = True\nexcept BudgetPause as exc:\n    print('PAUSED', exc)\nfinally:\n    debit()", True)
    cell("capture-info", """
## 3 · Measure throughput at three loads
After a one-pair warm-up each pilot measures 12 pairs at each of nine settings. The forecast uses
each engine's seconds per pair, observed startup cost, remaining cases, setup and 90 seconds for shutdown.
Reconnects, sustained throughput and Drive latency can change the actual time. Each later trace needs
a 10% timing margin. No sample count is shortened to meet the budget.

The full run has **36 TRACE_READY** markers, 18 per engine. Each trace covers 64 pairs, two lanes and
four attempts per lane. That gives **9,216 rollouts per engine**, 18,432 combined and at most 442,368
generated tokens in the measured workload. Warm-ups and pilots are separate. Compare output lengths
and success rates before interpreting latency. If every lookup fails, use the data only for systems timing.
""")
    cell("capture", RUN, True)
    cell("report-info", """
## 4 · Compare admission and save the evidence
**comparison.json** pairs both engines by block and condition. It summarizes generated tokens and
completed groups per wall second, lane p95 latency (95th percentile), verified accuracy and the simulated
cutoff admissions. Throughput pools counts over capture time only. Optional costs use the supplied
hourly price for those windows. Ratios divide SGLang by vLLM. Differences subtract vLLM from SGLang.

**replay.json** compares a lag cutoff, unrestricted completion order, bounded dispatch order and
synchronous service. Each virtual update takes 100 ms. The cutoff rejects groups over three updates old.
The simulator keeps durations fixed even though another schedule might affect batching. These simulated
times cannot establish learner speedup.

The archive includes both engine folders, raw replies, settings, versions, source, ledger and both reports.
Check that **evidence.zip** is visible on Drive before ending the session.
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
    if any(run_dir.glob("*/*.done.json")) or (run_dir / "evidence.zip").exists():
        raise RuntimeError("Pilot must stop before any measured cases")
    if "SERVER_READY" in run("PILOT_READY"):
        raise RuntimeError("Saved pilot should be reusable")
    ledger = run_dir / "budget.json"
    saved = ledger.read_bytes()
    ledger.write_text(json.dumps(dict(json.loads(saved), used_s=10800)))
    paused = run("PAUSED", MOCK_FULL="1")
    if "SERVER_READY" in paused or any(run_dir.glob("*/*.done.json")):
        raise RuntimeError("Exhausted time ledger must prevent further measurements")
    ledger.write_bytes(saved)
    run("Simulated runtime loss", failure=True, MOCK_FULL="1", MOCK_INTERRUPT="1")
    run("Incomplete run", failure=True, MOCK_REPORT="1")
    output = run("EVIDENCE_READY", MOCK_FULL="1")
    if output.count("TRACE_READY") != 26:
        raise RuntimeError("Expected exactly twenty-six remaining conditions")
    plan = json.loads((run_dir / "plan.json").read_bytes())
    order = [key[3:] for key in plan["order"]]
    results = json.loads((run_dir / "replay.json").read_bytes())["results"]
    report = json.loads((run_dir / "comparison.json").read_bytes())
    if (len(set(order)) != 9 or order[:9] != order[9:][::-1]
            or plan["passes"] != [["vllm", 1], ["sglang", 1], ["sglang", 2], ["vllm", 2]]
            or set(results) != {"vllm", "sglang"} or len(report["paired"]) != 18
            or any(len(units) != 18 or any(len(r) != 4 for r in units.values()) for units in results.values())
            or any(stats["rollouts"] != 432 or stats["tokens"] != 2592 or stats["A"]["accuracy"] != 1
                   for stats in report["totals"].values())
            or report["mode"] != "offline-mock" or report["comparison"]["accuracy_delta_pp"] != 0):
        raise RuntimeError("Missing or unbalanced comparison")
    if "SERVER_READY" in run("All conditions verified", MOCK_REPORT="1"):
        raise RuntimeError("Reporting should never start a server")
    first = run_dir / "vllm" / "b1-c02-slow-A.done.json"
    other = run_dir / "sglang" / first.name
    saved = other.read_bytes()
    other.write_bytes(first.read_bytes())
    run("Damaged or incompatible", failure=True)
    other.write_bytes(saved)
    trace = run_dir / "sglang" / "b1-c02-slow-A.jsonl"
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
