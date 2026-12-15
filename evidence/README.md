# Evidence ledger

## Controlled study

`study.json` contains the actual environment, shared defaults and the
configuration overrides for each arm. Each row is a training seed, with
held-out success in [0,1]. The original 12 arms and two exploratory
four-slot cutoff arms each have eight seeds. All use 150 updates.
`paired` reports within-seed differences, sample standard deviations
and ranges. Ordered and synchronous trajectories repeat across delay
directions when the dispatch sequence is identical. Treat each paired
seed as a single replicate.

`first-six.json` contains the first six pulls for seed 11, cutoff, B slow.
The first B job, at version 0, is pulled after five updates. All 32 attempts
expired, including 12 successes. Rerun the study to recover the other traces.
`sweep.json` uses the same clock with varying lag and delay. At cap three
and B duration three, B supplies 23.5 of 150 updates on average. These
sensitivity checks have no learned accuracies. See [the plan](../PROTOCOL.md)
for chronology.

## Real CPU serving

[Raw JSONL traces and request summaries](local/) use a fixed
[SmolLM2-135M-Instruct snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/commit/12fd25f77366fa6b3b4b768ec3050bf629380bac),
SHA-256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.
See [the local server recipe](../LOCAL.md) for the warm-up and exact
settings. macOS arm64 CPU, four PyTorch threads, Python 3.11.8, PyTorch
2.2.0, Transformers 4.32.1, FP32, 14 December 2026. Each measurement
ran once. The three conditions ran in the order below.

| Added delay | Generated tokens | Wall seconds | Tokens/s | A / B median group ms | Success |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 352 | 4.252 | 82.8 | 1008 / 1009 | 32/32 |
| A 750 ms | 352 | 5.869 | 60.0 | 1821 / 872 | 32/32 |
| B 750 ms | 352 | 5.789 | 60.8 | 880 / 1673 | 32/32 |

These short measurements include tool waits and HTTP. Scheduling,
batch formation and shared CPU load can move them. With all rewards
equal, these groups have no group-relative training signal. They are
useful for measuring latency only. Replaying B with four slots, a
hypothetical 100 ms update and cap three admits 8 A and 5 B jobs under
cutoff, compared with all 16 in order. The counterfactual assumes the
measured job durations remain fixed.

## Execution checks

- A six-step live-actor check used the same pretrained checkpoint, two
  actors, seed 7, one group of four attempts, a 30 ms tick, AdamW at 1e-6
  and two evaluation tickets per lane. Both lanes contributed three
  jobs and the largest observed age was one. The LoRA pilot trained
  460,800 adapter parameters for four CPU steps. These are plumbing checks.
- Two CPU Gloo learners and one learner were compared at seed 3 with
  `--mode keep --steps 4`. Final balanced probabilities differed by less
  than 2e-8. This covers one host and a tiny decoder. No multi-GPU,
  multi-node, accelerator throughput or vLLM benchmark result is claimed.
