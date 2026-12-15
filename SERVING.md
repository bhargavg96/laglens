# Measure a slow tool with vLLM

> This page covers the original lightweight control. See the [current 4B–35B plan](LARGE.md) for notebooks 01–05. For a run started with the original embedded source, resume from [its pinned notebook](https://github.com/bhargavg96/laglens/tree/ae54c189d40a081e79d800a40d3a7173dfe78cfb/notebooks).

Can a delay outside the model change which prompts reach an asynchronous
learner? This optional probe sends the same parcel lookup down two lanes.
A and B share a first prompt, sampling seeds and verifier. Only B waits
250 ms by default. The result is a timing trace for admission replay.
The server holds a fixed checkpoint throughout. The local training task
uses a different action space, so these rewards describe the probe alone.

## Run the serving experiment on Colab

Upload [Serving.ipynb](notebooks/Serving.ipynb) in a fresh T4 or L4 runtime.
Choose **Run all** and authorize Drive. This notebook runs independently of
the three training notebooks. Allow **one GPU-hour including setup** as a
planning target. The pilot measures the actual pace before a full run.
The client and simulator are embedded with SHA-256 checks. Only one runtime
should write to a given run name.

1. **INPUTS_READY** confirms the experiment plan and environment. The GPU
   path installs a separate Python 3.12 environment, checks CUDA and verifies
   the [model weights](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors)
   and tokenizer against the pinned revision. Budget about 15 GiB of free
   temporary disk for the environment, downloads and cache. The client
   connects only to a server on the same VM.
2. **SERVER_READY** follows the [health check](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/entrypoints/serve/instrumentator/health.py)
   and model-name check. After a one-pair warm-up, the notebook samples 12
   pairs for each of nine settings. **PILOT_READY** reports an estimate based
   on seconds per pair at each setting. It includes setup and the pilot,
   plus a second setup and warm-up at the original cost when planning a
   separate full run. It excludes final export and further reconnects.
3. Review the pilot, set **RUN_FULL** to true and **Run all** again. The
   notebook preserves the experiment size even if the forecast exceeds
   the target. Each **TRACE_READY** commits one trace, its summary and both
   checksums. The server stops after each invocation, including on exceptions.
4. **EVIDENCE_READY** follows replay and verification of
   `MyDrive/LagLens/serving/slow-tool-02/evidence.zip`. Check that Drive
   shows the archive before ending the session. It includes responses,
   group timings, pilot, summaries, configuration, environment, replay and
   source. The notebook reports elapsed time per invocation. The 18 units
   run serially on one GPU. Setup times and available GPUs vary by runtime.

### What the full comparison covers

Each block measures three settings at each load of 2, 6 and 12 concurrent
groups. First both lanes have zero delay, then A waits 250 ms, then B waits
250 ms. Block two reverses the entire order of the nine settings. Seeds 11
and 29 randomize which lane goes first in each pair, independently between
blocks. Both blocks reuse the same parcel IDs and model sampling seeds.
Treat these as timing repeats on the same prompts.

Each of 18 traces holds 48 pairs and four samples per group. In total,
864 pairs yield 1,728 groups, 3,456 HTTP requests and 6,912 two-turn
rollouts with a ceiling of 165,888 generated tokens. These counts exclude
the 864 pilot rollouts and the one-pair warm-up before each server session.
At the highest load, up to 48 candidate sequences can compete for 24 server
sequence slots per iteration. The trace includes any resulting queue time.
Replay matches the client concurrency for each trace and produces 72
schedule comparisons across the two blocks.

Rerun all cells with the same settings and GPU type to resume. Setup,
warm-up and an interrupted pilot or trace can repeat. The notebook validates
committed traces before skipping them. Use a fresh `RUN_NAME` for a changed
plan or environment. Once all 18 traces are committed, set
`REPORT_ONLY = True` to rebuild the report on CPU without downloads.

From the project directory, run `python tools/build_serving.py --smoke`
to verify the saved notebook locally. This exercises mocked completions,
interruption, recovery, reuse and rejection of mismatched or corrupted
artifacts. The first live GPU pilot remains outstanding.

## Run the same client on a Linux GPU host

The client uses the Python 3.10+ standard library. For a server on a
compatible Linux NVIDIA host, follow the [vLLM installation guide](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/)
in a separate environment. Both T4 and L4 are listed for [vLLM 0.32.0](https://pypi.org/project/vllm/0.32.0/).
Use the CUDA 12.9 wheels, FP16 and [Triton attention](https://docs.vllm.ai/en/v0.32.0/design/attention_backends/).
The example uses a [pinned Qwen2.5-0.5B checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B/commit/060db6499f32faf8b98477b0a26969ef7d8b9987)
with roughly 1 GB of model files.

```sh
uv venv --python 3.12 .venv/vllm
source .venv/vllm/bin/activate
uv pip install vllm==0.32.0 transformers==5.16.1 huggingface-hub==1.31.0 --torch-backend=cu129
revision=060db6499f32faf8b98477b0a26969ef7d8b9987
vllm serve Qwen/Qwen2.5-0.5B --host 127.0.0.1 --port 8000 \
  --revision "$revision" --tokenizer-revision "$revision" \
  --max-model-len 512 --generation-config vllm --no-enable-prefix-caching \
  --dtype half --max-num-seqs 24 --gpu-memory-utilization 0.65 \
  --enforce-eager --attention-backend TRITON_ATTN
```

These [server flags](https://docs.vllm.ai/en/v0.32.0/cli/serve/) avoid reusing
the other lane’s cached prefix and use vLLM sampling defaults where the client
leaves a field unspecified. From a second terminal in the LagLens directory,
warm up the server and inspect the actual outputs before increasing the load.

```sh
python -m laglens.serve --model Qwen/Qwen2.5-0.5B --pairs 1 --out runs/pilot.jsonl
python -m laglens.serve --model Qwen/Qwen2.5-0.5B --pairs 16 --group-size 4 \
  --concurrency 6 --order-seed 11 --delay-a-ms 0 --delay-b-ms 250 \
  --out runs/serve.jsonl > runs/serve-summary.json
```

The default base URL is `http://127.0.0.1:8000/v1`. The client sends
unauthenticated [completions requests](https://docs.vllm.ai/en/v0.32.0/serving/online_serving/openai_compatible_server/).
Use `--base-url` for another compatible endpoint. An optional
`--fleet-usd-hour` accepts your total serving fleet price in US dollars per hour.

## What gets timed

1. Submit adjacent pairs of groups, randomly choosing AB or BA for each pair.
   A separate random generator uses `--order-seed` (default 11) to make the
   submission order repeatable without changing the model's sampling seeds.
   Use `--fixed-order` to submit A first in every pair as a control. Up to
   `--concurrency` groups run at once, so arrival order can vary. Each group
   asks for `--group-size` samples in one request. The model must copy the
   requested parcel ID into a lookup call.
2. Wait for all first turns, then apply the lane delay once to the whole
   group. A valid lookup gets the locker number. A malformed call still
   pays the delay and gets `MISS`.
3. Send a batched list of follow-up prompts, one per first turn. Verify the
   returned locker number by exact match after stripping surrounding spaces.
   Both turns must finish with `stop`. A truncated turn gets zero reward.
   Each turn has a 12-token cap, newline stop and temperature 0.7.

The example after warm-up runs 32 groups, 64 HTTP requests and 128 rollouts,
with at most 3,072 generated tokens. Matching seeds do not guarantee matching
outputs under concurrent sampling. Check per-lane accuracy and token counts.
For controls, set both delays to zero, then swap which lane waits. Use fresh
output names and record the hardware, server flags and background traffic.

## Read the measurements

- Each JSONL row has a zero-based dispatch `id`, `lane`, `duration_ms`,
  generated `tokens`, `prompt_tokens`, injected `delay_ms` and the per-sample
  `rewards`. Inspect `turns`, `parcel` and `locker` to reproduce decisions.
  The writer sorts by ID. Rows `2i` and `2i+1` share parcel `i + 1000` and
  contain one group per lane. It publishes only after every group succeeds and
  refuses to overwrite an existing trace.
- Lane p50 and p95 are nearest-rank percentiles of group time from worker
  start through verification. They include HTTP, queuing at the server and
  the tool delay. With only 16 pairs the p95 is the sample maximum.
- Generated tokens per second divide summed API completion counts by the
  whole run’s wall time, counting overlapping requests once in the denominator.
  Prompt counts are API usage, including the repeated second-turn context.
  An optional price estimate multiplies elapsed hours by the fleet rate
  and divides by generated tokens in millions. Startup, warm-up and learner
  costs fall outside that window.

## Replay a proposed learner

```sh
python -m laglens.schedule runs/serve.jsonl --step-ms 100 --workers 6 --cap 3
```

The [replay](laglens/schedule.py) consumes the full trace, advancing a virtual
policy version once per admitted group. The example assumes a 100 ms update
and a lag limit of three versions for the cutoff rule. Replace 100 with a
measured update time for your target learner. Compare admissions by lane,
discarded groups, lag and admitted tokens across all four schedules. Replay
uses group durations as fixed inputs. Changing concurrency or admission can
alter server batching and queue times, so timings from this calculation alone
cannot establish a serving speedup.
