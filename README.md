# LagLens

**If a tool takes longer to answer, does an agent get fewer chances to learn it?**

An asynchronous RL learner can update a model while other workers wait on tools.
Discarding rollouts from older model versions can remove a whole skill from
the training set. LagLens makes that failure reproducible. Swap the wait
between two tools, hold the number of generated actions fixed, and check
both what the learner saw and what it learned.

[Mathematical formulation](RESEARCH.md) · [Study design](PROTOCOL.md) · [Local inference](LOCAL.md)

## A failure you can reproduce on a laptop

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
