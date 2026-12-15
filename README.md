# LagLens

**If a tool takes longer to answer, does an agent get fewer chances to learn it?**

An asynchronous RL learner can update a model while other workers wait on tools.
Discarding rollouts from older model versions can remove a whole skill from
the training set. LagLens makes that failure reproducible. Swap the wait
between two tools, hold the number of generated actions fixed, and check
both what the learner saw and what it learned.

[Mathematical formulation](RESEARCH.md) · [Study design](PROTOCOL.md) ·
[Training notebook](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/LagLens.ipynb) ·
[Serving notebook](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/Serving.ipynb)

## Technical report · CPU pilot

### The failure

The agent chooses a lookup tool, reads a bit, then copies it on task A
or inverts it on task B. Both decisions must be correct. A job has four
prompts, eight attempts per prompt and exactly two actions per attempt.
The learner takes one clipped group-relative policy step per admitted job.

In [one trace](evidence/first-six.json), job 1 started under version 0.
It returned 12 correct attempts out of 32. Five faster jobs had already
updated the learner. With a maximum lag of three, **all 32 attempts were
discarded**.

| Policy | B share of updates | Balanced success | Peak lag | Virtual ticks |
| --- | ---: | ---: | ---: | ---: |
| Drop lag > 3, six slots | 0.0% | 49.7% | 2 | 388 |
| Drop lag > 3, four slots¹ | 26.1% | 96.1% | 3 | 438 |
| Keep completion order, six slots | 48.5% | 98.6% | 11 | 214 |
| Preserve dispatch order, four slots | 50.0% | 99.3% | 3 | 489 |
| Synchronous, one slot | 50.0% | 99.3% | 0 | 1,237 |

These are **CPU training results with a simulated clock**. B takes 13 ticks,
A takes one, plus shared jitter. Entries are means over eight seeds except
peak lag, the largest accepted lag across seeds. Success averages the
probability of both correct actions over 64 unseen ticket IDs, two bit
values and both tasks. Jobs at the budget boundary are counted separately.
¹ The four-slot cutoff is a follow-up to separate concurrency from ordering.

Moving the delay to A reverses the failure. Over eight paired seeds,
B loses 99.3–99.6 percentage points of success when slowed under the
six-slot cutoff. Holding both durations at seven ticks yields a B share
of 48.8%. See [all 96 original and 16 follow-up runs](evidence/study.json)
and the [143-setting clock sweep](evidence/sweep.json). This is a diagnostic
on a 17,344-parameter Transformer. The effect on pretrained agents and
the performance of a GPU cluster are open questions.

### Why action ratios cannot fix missing tasks

Write $p_z$ for the share of task $z$ in the dispatched work. Let $a_z$
denote the fraction of those jobs used by the end of a fixed window.
The admitted mix $q$ follows from counting updates. The target $J$ gives
both tasks equal weight, where $J_z$ is exact two-turn success on task $z$.

$$
q_B=\frac{p_B a_B}{p_A a_A+p_B a_B},\qquad
J(\theta)=\frac{J_A(\theta)+J_B(\theta)}{2}.
$$

The learner records each sampled action's probability under the rollout
policy. For a retained action, let $r$ be its current probability divided
by that recorded probability given the same history. Let $A$ be terminal
reward standardized within a prompt group. The optimizer maximizes the
average of $\min(r A,\operatorname{clip}(r,0.8,1.2)A)$ with no reference
penalty. All-tied groups have zero advantage. This clipped, group-relative
surrogate addresses policy drift on observed actions. If $a_B=0$, there
are no B actions to reweight.

To bound lag at $K$ updates with capacity $C$, hold at most
$W=\min(C,K+1)$ outstanding jobs, admit in dispatch order, and refill only
after publishing each update. No more than $W-1$ earlier jobs can precede
the next job. This gives a hard lag bound and preserves complete A/B pairs
under the [single-learner assumptions](RESEARCH.md).

### The tradeoff

With B slow, keeping everything took 214 ticks and ordered admission took
489. The share of actions on the flat branch of the clipped loss dropped
from 5.80% to 0.65%. The same six-slot keep-all run with simulated four-bit
rollout weights changed mean balanced success from 98.55% to 98.57%.
Rounding used floating-point kernels, so it provides no speed or memory
evidence for a quantized runtime.

A separate [local inference measurement](evidence/README.md) used
SmolLM2-135M-Instruct on two-turn parcel lookups. Generated throughput
was 82.8 tokens/s with no added wait and 60.0 or 60.8 tokens/s with a
750 ms delay on A or B. These are three short CPU measurements on
a frozen model. They do not measure training or vLLM.

### The next test

For schedule $s$, let $D_s$ be the mean across both skills of the same
skill's fast-minus-slow success at the final update. Measure the paired
contrast $\Delta=D_{\rm cutoff}-D_{\rm ordered}$. A positive value means
ordering reduced the penalty associated with a slower tool. Report
initial and final success separately so that failing to improve can be
distinguished from losing a skill the model already had.

GPU results are pending. The report for each study will need the actual
step count, peak memory, per-task coverage, lag, paired seed effects and
time by condition. See the [decision criteria](PROTOCOL.md#pretrained-model-study)
and [the closest related work](RESEARCH.md).

## Run it

Use Python 3.10+ in a fresh environment. The small study uses only PyTorch,
has no dataset download and does not call an external model.

```sh
git clone https://github.com/bhargavg96/laglens.git
cd laglens
python -m pip install -e .
python -m unittest discover -s tests
python -m laglens.train --mode cutoff --slow B --out runs/demo
python -m laglens.train --mode ordered --slow B --out runs/ordered
python -m laglens.study --out runs/study
python -m tools.sweep --out runs/sweep.json
```

The matrix trains 112 models for 150 steps each. Repeating the study
command resumes at run boundaries after validating configurations, source
and PyTorch version. A standalone run requires a fresh destination once
complete. Add `--save-weights` to keep its final weights. Use
`--bits 4` or `--bits 8` for simulated per-row rounding of the actor's
linear weights. This changes sampling probabilities while retaining floating
storage. It does not measure a quantized kernel's speed.

## Choose a clock and model

| Path | What runs | Where to start |
| --- | --- | --- |
| Controlled training | Real gradients, seeded rollout timing and queue decisions | Commands above |
| Concurrent training | Frozen actors in a bounded thread pool, actual overlap and injected tool waits | `python -m laglens.train --live --tick-ms 5 --out runs/live` |
| Larger models | Single-GPU LoRA with a virtual queue, pinned SmolLM2 Instruct 135M, 360M or 1.7B | [Colab guide](COLAB.md) |
| Local inference | Loopback HTTP server with a short batching window and KV caching | [CPU serving guide](LOCAL.md) |
| vLLM inference | Frozen Qwen2.5-0.5B, a two-turn parcel lookup, timing and counterfactual queue replay | [Serving guide](SERVING.md) |

## Four T4/L4 experiments

| Open in Colab | Design | GPU-hour target |
| --- | --- | ---: |
| [LagLens](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/LagLens.ipynb) | SmolLM2-135M, 6 conditions × 5 seeds | 2 |
| [Scale](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/Scale.ipynb) | SmolLM2-360M, same 6 conditions and seeds | 3 |
| [Ablations](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/Ablations.ipynb) | 360M, 14 conditions × 5 new seeds | 5 |
| [Serving](https://colab.research.google.com/github/bhargavg96/laglens/blob/main/notebooks/Serving.ipynb) | vLLM, 3 loads × 3 delay settings × 2 blocks | 1 |

Start each with **Run all** and the default `RUN_FULL=False`. The
[11-hour plan](COLAB.md) is provisional. Review all four `PILOT_READY`
estimates including overhead before freezing a common training budget.
At 450 steps the three studies cover 58,500 updates. Model size 1.7B is
an optional replacement after its own L4 pilot. Set `RUN_FULL=True`
and rerun to train or measure. Use one writer per Drive folder.

The training checkpoint includes pending rollouts, optimizer and adapter
state. Each serving trace is committed separately. Every notebook writes
its own `evidence.zip` under `MyDrive/LagLens`. Offline tests exercise
all four notebooks. Actual T4/L4 execution, Drive persistence and vLLM
throughput remain unverified.

## Inside the distributed path

```sh
# Two CPU learners using Gloo on one machine
torchrun --standalone --nproc-per-node=2 -m laglens.train \
  --mode keep --steps 20 --out runs/gloo

# Optional single host with three CUDA devices. Two learners and an actor device.
torchrun --standalone --nproc-per-node=2 -m laglens.train \
  --device cuda --actor-device cuda:2 --live --workers 2 --mode ordered \
  --steps 20 --out runs/nccl
```

Rank zero admits whole jobs and broadcasts actions, observed states, rewards
and behavior log probabilities. Each learner computes group statistics
before sharding attempts. Equal shard sizes make the mean of local gradients
the global mean. DistributedDataParallel averages gradients, then all ranks
use the same norm cap and AdamW update. A 32-attempt job broadcasts
32 × 8 × 4 = 1,024 payload bytes. The FP32 gradient payload is 4P bytes for
P trainable parameters before collective overhead. Each rank replicates
the model, gradients and optimizer state. FP32 AdamW needs roughly 16P
bytes before activations, communication buffers and actor snapshots.

The live implementation copies a full model per outstanding job for
isolation. This is expensive for larger models, and copying to another
device can transiently use additional learner memory. Prefer the Colab
adapter path for a single accelerator. The CLI can also load a local HF
safetensors directory with `--model PATH --lr 1e-6` and `pip install -e '.[lm]'`.
Start with `--groups 1 --size 4 --eval-tickets 2 --workers 2`. This CLI
updates all weights. It requires distinct single-token continuations
` A` and ` B`. The optional `--bf16` flag autocasts the CUDA learner
forward pass. Log probabilities, ratios and optimizer weights stay FP32.

## Read the evidence

- `manifest.json` records settings, package digest and environment.
  `summary.json` is written last. `train_seconds` excludes evaluation
  and final tail drain. `drained_seconds` includes the drain. Only
  virtual runs have `virtual_ticks`.
- In `trace.jsonl`, each record represents one pulled job. Its attempts
  contain lane, ticket, observed bit, tool, reply, the two actor log
  probabilities and reward. The trace distinguishes age rejection from
  accepted prompts with zero reward variance. `ratio_outside` includes
  both sides of the clip interval. `clipped_fraction` counts actions
  on the flat branch of the surrogate.
- [Validation and raw serving traces](evidence/README.md) include CPU
  measurements, distributed parity and the limitations of each run.

The code is [MIT licensed](LICENSE). External checkpoints retain their
own licenses. To contribute, include a small deterministic test and
report whether the change affects timing, task coverage or policy quality.
