# LagLens v4 · A matched QLoRA study on one L4

A slow tool can get almost no practice when a trainer discards old
rollouts. Can a pretrained model still keep that skill? Test the same
training intervention at four sizes, then measure two serving engines
on a separate two-turn workload. Full-size GPU results are pending.

## Start here

1. Use the [five Colab links](README.md#five-colab-notebooks--4b-through-35b)
   or open a copy in Drive. Choose a single **NVIDIA L4** runtime for each.
   Each notebook verifies its embedded source and installs isolated
   dependencies on the VM. No GitHub checkout or model credentials needed.
2. For **01–04**, keep the same `RUN_NAME` and the default
   `RUN_FULL=False`. Run all cells in each. Wait for **GRADIENT_READY**
   and **PILOT_READY**. Pilot order is flexible. Running 04 last lets you
   reuse its 71.90 GB download when starting training on the same VM.
3. Once all four pilots are on Drive, set **RUN_FULL=True** in each and
   run all again. Start with the 35B model on the same runtime if possible.
   **MATCHED_PLAN** prints the common update count and matrix digest.
   All four notebooks must see the same matrix. At **TRAINING_COMPLETE**
   they build evidence automatically. The final report also writes
   **COMPARISON_READY** when all four evidence archives are present.
4. **05** runs independently. Use the same pilot-then-full sequence.
   One shared allocation covers vLLM and SGLang. Check both pilot
   responses, accuracy and the time projection before full capture.
5. After **EVIDENCE_READY**, confirm the archive is visible on Drive and
   disconnect the runtime. Use **REPORT_ONLY=True** on CPU to rebuild the
   analysis from completed artifacts. Keep the original run name.

The older [v3 notebooks](https://github.com/bhargavg96/laglens/tree/b08baf90c4e65e17f884035c9e1c96f2f82dde38/notebooks)
use a different intervention at 20B and 35B. Resume old runs from their
original notebooks. V4 writes to separate folders. The
[small-model controls](COLAB.md) remain available for T4 users.

## Inputs and capacity checks

| Notebook | Pinned source | Weight files, GB | Minimum free GPU MiB | Fresh local disk, GiB |
| --- | --- | ---: | ---: | ---: |
| [01](notebooks/01_Qwen_4B.ipynb) | [Qwen3.5 4B text NF4](https://huggingface.co/techwithsergiu/Qwen3.5-text-4B-bnb-4bit/tree/70db06548a71a853f12fc10b63d8c0961642ed74) | 3.12 | 9,000 | 24 |
| [02](notebooks/02_Qwen_9B.ipynb) | [Qwen3.5 9B text NF4](https://huggingface.co/techwithsergiu/Qwen3.5-text-9B-bnb-4bit/tree/220c703421073067939e7ad5cd733b5a85e07118) | 7.64 | 13,200 | 29 |
| [03](notebooks/03_GPT_OSS_20B.ipynb) | [gpt-oss-20b NF4](https://huggingface.co/unsloth/gpt-oss-20b-unsloth-bnb-4bit/tree/4e0b9dea13d69ffbe5b848cd5c9b01a32e85dd74) | 12.53 | 16,500 | 33 |
| [04](notebooks/04_Qwen_35B.ipynb) | [Qwen3.6 35B-A3B BF16](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) | 71.90 | 20,700 | 88 |
| [05](notebooks/05_Serving.ipynb) | [Qwen3 4B Instruct 2507 FP16](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | 8.04 | 15,360 | 44 |

These are preflight thresholds. A successful backward pass on the actual
hardware is essential. Allow 5 GiB available host RAM for 01–02, 9 GiB for
03–04 and 6 GiB for 05. Check free Drive space separately. Two generations
of FP32 adapter and optimizer state across 42 runs can require about
1–2 GB per model plus traces and archives. Allow roughly 8 GB across the
study. Models and environments stay on ephemeral storage.

**35B is an experimental L4 pilot.** A checkpoint named 4-bit may keep
its expert matrices in BF16. Notebook 04 downloads the original 26 shards,
verifies their digests and memory-maps each shard on CPU. It converts the
text model to double-quantized NF4 one expert or linear layer at a time.
The frozen expert banks remain packed on GPU. The custom backward pass
decodes transposed products in bounded tiles to propagate the input
gradient. The 20B checkpoint already contains individually packed experts.
Both retain just the embedding rows used in the complete task grid and
two output rows, and exclude the vision and multi-token prediction heads.
See [the loader](large/moe.py) and [pinned manifests](large/moe_assets.py).
A failed load or nonfinite update stops the experiment. There is no
output-head or synthetic substitution.

## What the budget means

Five allocations of **180 minutes** give 15 hours of active notebook
time, including setup, both serving engines, pilot, training and analysis.
Keep the remaining hour of a 16-hour allowance for interruptions. It is
not automatically allocated. Use one run name and one writer per model.
All clocks are local estimates. They cannot meter idle Colab sessions,
uncommitted time after a crash or actual billing. Do not keep idle runtimes
connected. Starting a new experiment does not erase time already spent.

Training uses a separate logit-margin test for gradient connectivity and
an AdamW step. It then reinitializes every adapter before the four real
pilot updates. Each pilot records runtime, projection names, moved matrices,
trainable parameters, GPU allocation and reservation peaks, tied rewards,
samples, rescoring, learning, held-out evaluation and checkpoint times.
A numerical fixture is necessary because a reward group can have zero
variance even when the gradient path is valid. The fixture never enters RL.

The [planner](large/matched.py) replays the seeded queue, counting generated
jobs, including drops. After warm-up, it estimates each cost using the
mean and the maximum observed time. It budgets preparation already spent,
a second cold setup and load, measured evaluation and Drive overhead, and
a three-minute reserve. For each size it evaluates 48, 32, 24, 16, 12
and 8 updates per arm. Use the largest count for which **all four**
slow estimates fit. This is 336–2,016 updates per model across 42 runs.
Only timings enter this choice. A short pilot can miss expensive cases.

- **PILOTS_PENDING** lists the missing pilots. Run those first.
- **BUDGET_PAUSED** means the smallest common matrix does not fit or the
  allocation is used up. Save the cost evidence. Incomplete matrices
  cannot support the intended cross-model claim.
- **PAUSED** at a safe boundary preserves the latest progress. Resume
  with unchanged settings and hardware while time remains. A hard
  timeout or an abrupt VM loss can repeat the last uncommitted unit.
- If 04 cannot fit, report its peak memory or failure separately. Changing
  its adapter targets or shortening its runs would break the comparison.

## Intervention and estimand

Training uses ticket IDs 0–191. The agent chooses a tool, sees one bit and
must copy or invert it according to the instruction. Two prompts per job,
four attempts per prompt and two actions per attempt give 16 sampled actions
per job. The verifier gives one only when both actions are correct.
Held-out success enumerates tickets 192–207, both tasks and both bits.
Both turns use the literal single-token continuations ` A` and ` B` after
`Reply:`. The plain completion interface isolates the two choices. It does
not measure open-ended chat or reasoning ability.

All four training studies use the [same 14 arms](laglens/scale.py). Swap the slow
lane for six schedules. Drop lag above three with six slots, retain all
with six slots, preserve dispatch order with four, apply the cutoff with
four, train synchronously, and remove behavior correction from keep-all.
Add two equal-delay cutoff controls with fixed and randomized dispatch
precedence. Replay a simulated clock. Every admitted job triggers one
clipped, group-relative update with FP32 log probabilities, no reference
penalty, a 0.2 clip radius and unit gradient norm cap. AdamW uses 0.01
weight decay. Log tied groups, since they supply no reward gradient.

For each seed and schedule, average the fast-minus-slow change for each
skill. The primary effect is that delay penalty under cutoff minus the
penalty under ordering. Follow the [predeclared criteria](PROTOCOL.md#pretrained-model-study)
at each size separately. Require at least a ten-point penalty on each
skill under cutoff and five points of improvement in the mean penalty
under ordering. Check the lag bound, coverage and the five-point margin
against synchronous success in both directions. Report every paired
difference and descriptive uncertainty, including null and reversed
results. Compare each skill's initial and final probabilities and inspect
tied groups before diagnosing why a deficit occurred. A near-perfect
initial policy can leave little opportunity for improvement.

### Four QLoRA policies

Use [QLoRA](https://arxiv.org/abs/2305.14314) with a double-NF4 backbone,
BF16 compute, FP32 adapter matrices and likelihoods. Identical means the
same rule for placing adapters. Target every explicit attention query and
value projection, with rank 8, scaling 2, no dropout, and zero output
matrix at initialization. Keep expert and recurrent blocks frozen. Use
seeds 11–13, AdamW at 0.0001 and paired initialization within seed.
There are 8, 8, 24 and 10 targeted pairs respectively. GPT-OSS uses
both sliding and full attention. Qwen uses its full-attention projections.
The number of trainable parameters therefore differs. Log the observed
counts for every model.

Both model families recompute logits under the current adapters. The
tokenization table contains all possible prompt strings, with no cached
policy features. Repeated histories use the same forward result with
gradients accumulated by inverse indexing. The backward pass checkpoints
microbatches of up to four unique histories. The queue is virtual and
the gradient updates are real. Architecture, pretraining, quantization
source and expert routing differ. These experiments test sensitivity to
delay within each checkpoint. They cannot identify a causal scaling law.

## Serving

Notebook 05 uses [vLLM](https://docs.vllm.ai/en/v0.32.0/cli/serve/) and
[SGLang](https://github.com/sgl-project/sglang/tree/v0.5.9)
in separate Python environments on the same L4. The servers run one at
a time on loopback with the same frozen FP16 checkpoint, greedy decoding,
512-token context, 16 scheduled requests and a target cache of 10,240
tokens. Eager execution and disabled prefix reuse reduce confounds.
The releases use different software stacks, so measure the whole serving
configuration. This comparison does not exercise live weight updates.

Each attempt requests a parcel, waits for the lookup and returns a locker
number. Cross concurrency 2, 6 and 12 with no wait, A +250 ms and B +250 ms.
Reverse the grid in the second block. Each engine runs 18 traces × 64 pairs
× 2 lanes × 4 attempts = 9,216 attempts. Exclude pilot and warm-up. Compare
tokens and groups per second, accuracy and per-lane p50 and p95 latency.
If a fleet rate $c$ dollars/hour is provided and observed output is $u$
tokens/second, cost per million generated tokens is $10^6c/(3600u)$.
Replay measured timings against four simulated policies using a
hypothetical 100 ms learner. The servers do not generate training
rollouts for 01–04.

## Recovery and evidence

Keep each archive in its model directory under `MyDrive/LagLens/v4/`.

| Output | Contents |
| --- | --- |
| `01…04/<run>/study/evidence.zip` | Final plan, pilot, diagnostics, histories, predictions and paired effects |
| `comparison-<run>.json` | Four matched effects and hashes of the corresponding archives |
| `05_Serving/<run>/evidence.zip` | Both engines' traces, environment, comparison, throughput and queue replay |

With default settings, training uses `swap-01` and serving uses
`qwen3-4b-01`. On a clean pause, training saves adapters, optimizer
state, pending actions and their original likelihoods, history and RNG
state. Two alternating slots allow recovery after an incomplete write.
Normally up to ten updates can repeat. Each serving trace commits
separately. Drive sync can lag. Reinstalling dependencies and downloading
weights on a new VM may consume a significant part of the remaining time.

## Validation

The offline suite covers real NF4 on miniature language models, reference
forward and gradient comparisons, scheduler recovery, crossed or missing
pilots and matrix validation. Saved notebooks are exercised with synthetic
CPU models or mock HTTP servers. Full L4 training, live vLLM and SGLang
serving, Colab disk availability, timing and recovery on the Drive mount
still require the pilots.

```sh
python -m unittest discover -s tests
python tools/build_large.py --check --smoke runs/offline-v4
python tools/build_serving_large.py --check --smoke
```

The miniature NF4 tests require the training dependencies pinned in
[large/qlora.py](large/qlora.py) with PyTorch 2.10.0. Hardware-specific
tests skip if a local CUDA snapshot is unavailable.
