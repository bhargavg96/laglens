# What happens when the agent already knows the task?

A queue can exclude slow tasks even when an experienced agent can still
solve them. The [CPU pilot](README.md#technical-report--cpu-pilot) found a
large delay penalty in a decoder trained from scratch. The larger study
asks whether the missing practice also hurts an already trained policy.
This plan was revised before running any large checkpoint. GPU results
are pending.

## Five independent notebooks

Use the [Colab launch links](README.md#five-colab-notebooks--4b-through-35b).
Select one fresh GPU per pilot. Each notebook contains its own code and
builds an isolated Python 3.12 environment. No model credentials are required.

| Notebook | Pinned checkpoint | Weight file(s), decimal GB | Minimum free GPU MiB checked | Intended runtime |
| --- | --- | ---: | ---: | --- |
| [01](notebooks/01_Qwen_4B.ipynb) | [Qwen3.5 4B text NF4](https://huggingface.co/techwithsergiu/Qwen3.5-text-4B-bnb-4bit/tree/70db06548a71a853f12fc10b63d8c0961642ed74) | 3.12 | 9,000 | T4 or L4 |
| [02](notebooks/02_Qwen_9B.ipynb) | [Qwen3.5 9B text NF4](https://huggingface.co/techwithsergiu/Qwen3.5-text-9B-bnb-4bit/tree/220c703421073067939e7ad5cd733b5a85e07118) | 7.64 | 13,200 | L4 preferred, T4 pilot |
| [03](notebooks/03_GPT_OSS_20B.ipynb) | [gpt-oss-20b MXFP4](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8) | 12.11 | 14,000 | L4 preferred, T4 conditional |
| [04](notebooks/04_Qwen_35B.ipynb) | [Qwen3.6 35B-A3B UD-Q3_K_M](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c) | 16.60 | 19,800 | L4 |
| [05](notebooks/05_Serving.ipynb) | [Qwen3 4B Instruct 2507 FP16](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | 8.04 | 12,800 | T4 or L4 |

These screens are estimates. Weight files exclude working memory, KV cache,
activations, CUDA libraries and optimizer state. The [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)
has 16 GB of memory and the [L4](https://www.nvidia.com/en-us/data-center/l4/) has 24 GB.
A hypothetical 35 billion weights at four bits alone take 17.5 GB. Sparse
activation reduces computation, while the model's experts still need storage.
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) also lists a
20B n-gram table and a 2B multi-token prediction component. That makes its
headline size a poor memory estimate. The chosen 35B checkpoint has an
available smaller quantization with room for a short context on L4.

The primary models are community text-only derivatives of
[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B).
The larger probes are mixture-of-experts models with roughly
[21B total and 3.6B active](https://huggingface.co/openai/gpt-oss-20b)
and [35B total and 3B active](https://huggingface.co/Qwen/Qwen3.6-35B-A3B).
Checkpoint terms apply separately. The notebooks pin revisions and verify
the weight digests.

## Decide on cost first

1. Run 01 through 05 once with **RUN_FULL=False**. Allow Drive access.
   The pilot records the actual model, runtime, memory checks and timings.
   Keep 01 and 02 on the same GPU type and precision if possible.
2. **PILOT_READY** records a projection. Allow three hours per notebook,
   including setup and pilot, plus one hour across all five for unexpected
   overhead. Five full allocations total 15 hours. A short run can finish
   early. A runtime assignment or the proposed horizon is never guaranteed.
3. Budget on the slower scenario, including the remaining feature passes
   and another model load if needed. Each primary notebook proposes
   14 × 3 × 48 = 2,016 updates. With 30 minutes spent elsewhere the ceiling
   is 4.46 seconds per admitted update. Each head notebook proposes
   14 × 5 × 240 = 16,800 much cheaper CPU updates. The pilot times sampling,
   rescoring, learning, evaluation and saving. A four-step sample can miss
   slow cases. Observe free Drive quota too. Two checkpoint generations per
   run can use more than a gigabyte per primary notebook.
4. If the allocation is too tight, choose the smaller common even horizon
   within a pair based only on cost. Use fresh run names and repeat pilots.
   Retain all arms and seeds. Count time already spent across run names.
   For serving, reduce PAIRS equally across conditions before collection.
   Disclose any change in the report.
5. Set **RUN_FULL=True** and run all cells. On **PAUSED**, resume under
   the same run name and device while time remains. A soft deadline can be
   exceeded by setup or an in-progress unit. The ledgers cannot track idle
   VMs or stop billing. Disconnect the runtime when finished.

## Intervention and estimand

Training uses ticket IDs 0–191. The agent chooses a tool, sees one bit and
must copy or invert it according to the instruction. Two prompts per job,
four attempts per prompt and two actions per attempt give 16 sampled actions
per job. The verifier gives one only when both actions are correct.
Held-out success enumerates tickets 192–207, both tasks and both bits.
Both turns use the literal single-token continuations ` A` and ` B` after
`Reply:`. The plain completion interface isolates the two choices. It does
not measure open-ended chat or reasoning ability.

All four studies use the [same 14 arms](laglens/scale.py). Swap the slow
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
at 4B and 9B separately. Require at least a ten-point penalty on each
skill under cutoff and five points of improvement in the mean penalty
under ordering. Check the lag bound, coverage and the five-point margin
against synchronous success in both directions. Report every paired
difference and descriptive uncertainty, including null and reversed
results. Compare each skill's initial and final probabilities and inspect
tied groups before diagnosing why a deficit occurred. A near-perfect
initial policy can leave little opportunity for improvement.

### Primary training · 01 and 02

Use [QLoRA](https://arxiv.org/abs/2305.14314) on the frozen NF4 text model.
Add rank-eight adapters to query and value projections of the eight
full-attention blocks. The other layers stay fixed. Each arm starts from
the same random adapter initialization for a given seed. Recompute both
decisions with the current weights. Only tokenization is precomputed.
Use seeds 11–13 and learning rate 0.0001. FP16 on T4 and native BF16 on L4
are separate numerical settings. The code keeps adapter weights and the
two-row readout in FP32, uses activation checkpointing in four-history
microbatches and stops on nonfinite gradients. See [the implementation](large/qlora.py).

### Frozen representation checks · 03 and 04

Use [llama.cpp through the Python CUDA binding](https://github.com/abetlen/llama-cpp-python/releases/tag/v0.3.37-cu124)
once per history, with additional repeatability checks. A ticket has two
lanes and five possible histories per lane, one before acting and four
after a tool choice and observation. This gives 2,080 histories.
The pilot prepares 260. Reset the context between prompts and check that
repeated scores agree. Cache the two action logits and 1,024 evenly spaced
vocabulary logits. No labels, future choices or rewards enter the features.
Normalize each 1,024-vector by its own mean and standard deviation with
layer-normalization epsilon 0.00001.

For frozen action logits $z$ and normalized features $x$, the trainable
correction is $2VUx$ with $U$ of shape 8 × 1,024 and $V$ of shape 2 × 8.
Start $V$ at zero. Train the 8,208 head parameters using seeds 11–15 and
learning rate 0.001. Fresh samples use the updated constrained policy.
Only inference on the frozen models needs the GPU. Head updates can run
on CPU. The evidence records the head's parameters separately from the
checkpoint identity. No gradient reaches a 20B or 35B backbone. Never
interpret the four rows as a scaling law. Precision, model family and
trainable layers differ. See [the cache and head](large/features.py).
The [scorer](large/gguf.py) also pins 4B and 9B for optional head controls
outside the five-notebook budget.

## Serving

Notebook 05 measures [vLLM 0.32.0](https://docs.vllm.ai/en/v0.32.0/cli/serve/)
on a frozen 4B instruction checkpoint. A separate locker task requests a
parcel lookup and returns the locker number. Cross concurrency 2, 6, 12
with no wait, A +250 ms and B +250 ms in two reversed blocks. Each trace
has 256 pairs × 2 lanes × 4 attempts. Across 18 traces that gives 36,864
attempts with at most 884,736 generated tokens. Exclude warm-up and pilot.
Use the observed token counts, latency percentiles, verifier success
and elapsed seconds. At fleet rate $c$ dollars/hour and output throughput
$u$ tokens/second, cost per million output tokens is $10^6c/(3600u)$.
The KV allocation is 1.5 GiB for up to 16 active sequences at 512 tokens.
Replaying the traces with a hypothetical 100 ms learner estimates
admission under a scenario. Live distributed training remains untested.

## Recovery and evidence

Use one writer per `MyDrive/LagLens/v3/<notebook>/<run>`. Drive sync
can lag. Large models and wheels are cached on the VM. They can be
downloaded again after a reset. The feature cache commits at most 80
histories at a time with checksums. When all shards are present, use
`CACHE_ONLY=True` on CPU to resume head training without a model download.
A clean training pause saves pending actions and behavior likelihoods,
adapters, optimizer, RNG and history. Two alternating slots allow fallback
after a partial write. A sudden disconnect can repeat work since the last
valid slot, normally up to ten updates. Serving commits each trace
separately. Keep the same source, plan, GPU type and package versions
for GPU restarts. Identical CUDA arithmetic across machines is not assured.

After **TRAINING_COMPLETE**, the notebook checks saved predictions,
pairs seeds, and writes **EVIDENCE_READY**. Use **REPORT_ONLY=True**
on CPU to repeat analysis from completed files. Keep each `evidence.zip`
under its notebook name. Training archives contain the plan, pilot, traces,
predictions, diagnostics, paired contrasts and any cache manifest. The
serving archive contains its trace summaries and simulated replays.
Exclude weights and private Drive files from publication.

## What has been checked

Offline tests exercise synthetic notebook execution, resume, damaged
checkpoints, mismatched plans, the two-row readout, feature indexing and
report-only analysis. A small local GGUF completed the full 2,080-history
cache and eight head updates. A miniature Qwen3.5 model exercised NF4 and
backpropagation on CPU. These checks establish code paths only.

```sh
python -m unittest discover -s tests
python tools/build_large.py --check
python tools/build_large.py --smoke runs/offline-v3
python tools/build_serving_large.py --check --smoke
```
