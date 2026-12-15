# LagLens comparison plan

Specified before running the comparison on 14 December 2026. This is a
mechanism check in an intentionally small environment. The two rules are
symmetric in their action space. Task difficulty, model capacity and
optimizer response need not be symmetric.

1. Alternate dispatches A, B, A, B. A job carries four prompts from one
   lane with eight independent attempts each. Every episode always emits
   two binary actions. A requires lookup A and copying a bit. B requires
   lookup B and inverting it. Success requires both actions to be right.
   Paired jobs share tickets, bits and jitter. Draw training tickets 0–191.
2. Simulate six outstanding jobs. One learner update costs one tick,
   publishing its version on completion. A job takes 1 or 13 ticks plus
   the same uniform [0, 0.5) jitter for each pair. Swap the slow lane.
   For the equal-delay control both take 7 plus jitter. The clock is
   independent of model outputs. Reject a job only if its lag exceeds
   three, measured before the update. Report still-pending jobs separately.
3. Compare with taking all jobs in completion order, dispatch order with at
   most four outstanding jobs, and a one-job synchronous reference. Use
   the same group-relative objective throughout. Include a four-bit rounded
   rollout ablation with unfiltered asynchronous admission. Replay the same
   starting parameters and per-job random seeds. Change one factor per pair.
4. Train the tiny decoder for 150 optimizer steps per run with AdamW
   (lr 0.001, weight decay 0.01), gradient norm cap 1, ratio clip 0.2.
   Count even all-tied batches as optimizer steps. Log these explicitly.
   Evaluate exact stochastic success on 64 unseen ticket IDs crossed
   with both bit values per lane. This tests invariance to ticket identity,
   not transfer to new rules. No checkpoint selection.
5. Pair seeds 11–18 across arms. Report means, seed-level differences,
   and spread. Seeds replicate initialization, task draws, timing jitter
   and action sampling. They are not independent datasets or machines.
   Use different seeds for plumbing tests. Completed runs have immutable
   per-run summaries. Resume the matrix at run boundaries.

**Primary test.** Does the slow lane supply under 40% of admitted jobs
in both swap directions with a cutoff? Equal-delay share should be within
five percentage points of half. If either condition fails, the proposed
selective exclusion is not established here. Separately ask if moving
the delay to a given lane reduces its mean final success by at least ten
percentage points for *both* lanes. Otherwise narrow the claim to the
observed direction or admission alone.

**Preservation.** For an alternative to pass, each lane must supply
45–55% of admissions and mean balanced success must be within five
points of synchronous or better in both directions. Report simulated
time, discarded jobs, lag, ratio tails, clipping, zero-variance groups
and weaker-lane success even if a method passes. Matched optimizer
exposure does not match generated attempts or virtual time. Do not
infer hardware speedups from ticks. A separate live-clock smoke test
checks overlap. A pretrained checkpoint test checks only execution.

## Amendment after a clock-only pilot, before training

The fixed A-first equal-delay control failed in development (seed 3,
90 A and 60 B on 150 admissions). With paired jitter, simultaneous
refills and ID tie-breaking, the clock repeatedly dropped the second
member of a pair. Keep that control and add a seeded coin flip for the
dispatch order within **each** pair for all primary runs, identical across
arms. This removes systematic precedence while retaining the exact
same paired delays, work and group size. Apply the five-point check to
the across-seed mean. No model was trained in the scheduler pilot.

## Exploratory checks added after the primary comparison

The cutoff excluded all slow jobs in the 16 primary swap runs. To test
whether reducing concurrency alone accounts for the ordered result, add
a four-slot cutoff in both directions on the same seeds. If it preserves
the same task split and accuracy as ordered, the data do not support
crediting dispatch order. Report all 16 runs separately from the 96
original runs. These are paired sensitivity checks on the same task.

Sweep the slow job's nominal duration from 1 to 13 and the allowable lag
from 0 to 10 with six slots and B designated as slow. Hold the same seeds,
paired jitter, fast duration of 1 and 150 accepted jobs. This is a clock
calculation only. No new policy is trained for the sweep. The (1,1)
cell differs from the equal-duration training control (7,7).

## Pretrained model study

Proposed on 14 December 2026 after the CPU study and before any Colab
training. The revised [five-notebook plan](LARGE.md) supersedes the
[small-model proposal](COLAB.md). Pooled timings from the four QLoRA pilots select
a common update count. The fifth pilot budgets both serving engines separately
from the training comparison.
Do not tune exposure on final scores. Compare GPU types only under a
separate design that fixes training precision and hardware-related confounds.

For each seed, compute skill z's final success when fast minus its final
success when slow. Average over both z to obtain each schedule's delay
penalty D. The primary contrast is the cutoff penalty minus the ordered
penalty. The macro-average gives both skills equal weight. Use each
seed as the independent unit and report every paired contrast, mean,
range and a descriptive 95% percentile interval (10,000 resamples of
whole paired seeds, bootstrap seed 17). Do not treat repeated tickets or
both swap directions as independent training replicates.

- **Exposure.** Under cutoff, require the slower task to supply under 40%
  of jobs in both directions and randomized equal-delay mean A share of
  45–55% in each cohort. The simulator determines coverage. This
  is a manipulation check only.
- **Learning.** At each of the four QLoRA scales, require a mean loss of at least
  ten percentage points per task when made slow under cutoff, and a mean
  reduction in D of at least five points under ordering. Otherwise
  narrow the claim to the surviving model or to exposure alone. A
  fast-minus-slow difference does not imply forgetting. Check the
  difference from the same model's initial predictions.
- **Preservation.** Ordered runs must satisfy the lag cap of three and
  45–55% task shares. Compare mean balanced success against synchronous
  within each checkpoint, with a five-point noninferiority margin in
  each direction as a descriptive screen. Report the virtual time cost,
  actual GPU memory and per-seed variation.
- **Mechanism.** The four-slot cutoff isolates the effect of concurrency.
  Replaying completion order without behavior ratios tests the value of
  the correction. Two equal-delay controls identify systematic dispatch
  precedence. Use the same rank-eight attention adaptation and training
  budget at all four sizes. Different model families and attention layer
  counts still prevent a causal claim about size alone.
- **Serving.** [The serving study](LARGE.md#serving) compares vLLM and SGLang
  at the same fixed checkpoint. Replay durations at specified learner times and
  report timing and token counts separately from the model training tests.
  If all rewards tie, the trace can test timing but supplies no learning
  evidence.

The task tests two constrained actions and held-out ticket IDs. A
free-form multi-tool agent and an accelerator cluster are distinct
follow-ups. Do not use this benchmark to claim either setting has been
validated.
