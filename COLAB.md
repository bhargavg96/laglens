# Plan LagLens on a T4 or L4

> This page covers the original lightweight control. See the [current 4B–35B plan](LARGE.md) for notebooks 01–05. For a run started with the original embedded source, resume from [its pinned notebook](https://github.com/bhargavg96/laglens/tree/ae54c189d40a081e79d800a40d3a7173dfe78cfb/notebooks).

Upload each notebook directly to [Colab](https://colab.research.google.com/).
Each carries its own Python source and writes to a separate Drive folder.
Start with pilots. **About 11 GPU-hours** is the combined planning target.
Actual time depends on the GPU, serving load, installation and Drive speed.

| Notebook | Question | Model | Seeds | Conditions × steps per seed | All updates | GPU target |
| --- | --- | --- | --- | --- | ---: | ---: |
| [LagLens.ipynb](notebooks/LagLens.ipynb) | Can waiting exclude a skill? | 135M | 11–15 | 6 × 450 | 13,500 | 2 h |
| [Scale.ipynb](notebooks/Scale.ipynb) | Does the effect survive a larger checkpoint? | 360M | 11–15 | 6 × 450 | 13,500 | 3 h |
| [Ablations.ipynb](notebooks/Ablations.ipynb) | Which parts of the training rule matter? | 360M | 21–25 | 14 × 450 | 31,500 | 5 h |
| [Serving.ipynb](notebooks/Serving.ipynb) | How much do actual tool waits cost? | Qwen2.5-0.5B | Separate serving controls | Inference only | 0 | 1 h |

The first three notebooks train low-rank adapters on frozen SmolLM2 Instruct
checkpoints. The models make real decisions and receive real gradient updates.
A **simulated clock** isolates the external delay. The fourth notebook measures
vLLM inference and replays recorded times against a simulated learner.
For actual threaded overlap, see the separate `python -m laglens.train --live`
workflow. No notebook measures distributed training speed.

## Pilot before freezing the study

1. Choose a T4 or L4. Run all cells in each notebook with `RUN_FULL = False`
   and `REPORT_ONLY = False`. Authorize the Drive mount. Check **PILOT_READY**
   for all four notebooks. Each training pilot uses four separate updates.
   Serving records pilot traces and its own time estimate.
2. Inspect peak allocated memory, per-condition projections and
   `estimated_serial_minutes` in each training `pilot.json`. The second value
   uses the slowest observed operation times after warm-up and sums across
   conditions and seeds. It includes loading, evaluation and checkpointing.
   Allow extra time for the pilots, installation, downloads and repeated
   sessions. Sum all three slower estimates, the serving estimate and the
   extra time. Compare with the 10–12 GPU-hour range. A slow scenario is
   a sensitivity check. Later operations can take longer.
3. Before any full run, compare each slower training estimate with its own
   allocation. The default budgets allow about 0.53, 0.80 and 0.57 seconds
   per update respectively, including overhead. If needed, divide 450 by
   the largest estimate-to-allocation ratio as a first approximation to
   a common affordable step count. Round down, leave setup headroom and
   repeat the pilots under a new `RUN_NAME` to check fixed costs. Freeze
   the **same step count** across all training conditions. Preserve the two
   primary seed lists and the independent ablation seeds. No budget warning
   automatically changes training exposure or starts a new study.
4. Set `RUN_FULL = True` in the first code cell of the chosen notebook and
   rerun all cells. Run one writer per notebook folder. On one GPU the
   four allocations add up in active wall time. Additional GPUs can reduce
   elapsed time while consuming the same aggregate GPU-hours. Use comparable
   GPU types and identical precision for model comparisons.

Scale also offers **1.7B** as an opt-in replacement for the 360M primary
checkpoint. Pilot it separately on L4 and review the projection before
substituting it. Running both sizes adds compute outside the four-notebook
budget. The 360M ablation always retains its own primary controls.

## What to compare

Each training job contains two prompt groups of four attempts each.
An attempt must choose the right tool and copy or invert its bit.
The primary comparison swaps the delayed tool under a six-slot cutoff,
six-slot unfiltered completion order and four-slot dispatch order. Compare
each task's success before and after training on 16 unseen tickets crossed
with both bit values. A pretrained model may already know both skills.

For each seed, compare the same task when fast and slow. Within each delay
assignment, compare balanced success and weaker-task success under each
schedule, together with admitted shares and lag. The 360M ablations repeat
the six primary conditions on independent seeds. Compare ordered against
four-slot cutoff, keep-all against uncorrected keep-all, and both against
synchronous training. Two equal-delay controls compare fixed and randomized
dispatch order at seven ticks. Pair contrasts **within** the ablation seed
set. Treat agreement with the primary run as replication.

## Resume and collect

The default training folders under `/content/drive/MyDrive/LagLens/` are
`LagLens-135M/delay-swap-01/`, `Scale-360M/delay-swap-01/` and
`Ablations-360M/delay-swap-01/`. The optional Scale preset uses
`Scale-1.7B/`. Serving writes under `serving/`. Check the exact path printed
by each notebook and keep the four archives in separate folders.

- **PAUSED** means a training session reached its soft window, initially
  90 minutes from launching the training command. To resume, rerun all
  cells with the original notebook, model, run name and scientific settings.
  `MINUTES` and `CHECKPOINT_EVERY` can change. Completed runs are verified
  and skipped. After a lost VM, work since the last readable checkpoint
  may repeat, typically up to 10 updates at the default interval. A mount
  failure can lose more. A soft pause allows time to save.
- **TRAINING_COMPLETE** triggers reporting. To regenerate a report later,
  use CPU, the original settings and `REPORT_ONLY = True`. This skips
  model setup and training. For Serving, wait for **TRACE_READY** for
  each condition. See [serving details](SERVING.md).
- **EVIDENCE_READY** marks the verified `evidence.zip` in each run folder.
  Confirm Drive visibility before disconnecting. Retain the run folders
  for resuming. For review, download only the four distinct archives.

A changed source bundle, model, seed set, optimizer, resolved precision,
training exposure or evaluation protocol requires a fresh run name.
If the identity check fails, recover the original settings or start a fresh
study. Keep previous results intact.

## Choose the model before training

The [SmolLM2 model family](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
is publicly available under Apache 2.0. Each preset links to its frozen revision.
Start with **135M** on either GPU. The [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)
has 16 GB nominal memory and the [L4](https://www.nvidia.com/en-us/data-center/l4/)
has 24 GB. The notebook measures available memory before downloading.
Auto precision uses FP32 frozen weights on T4 to avoid unscaled FP16 overflow.
It uses BF16 on L4 when [compute capability](https://developer.nvidia.com/cuda/gpus)
and PyTorch indicate native support. Adapter parameters remain FP32.
For the optional 1.7B preset, L4 gives more headroom and lowers host RAM needs.

These advisory estimates round up to 0.1 GiB for the default batch.
Sampling at dispatch uses the learner's frozen base. The screen budgets
one copy plus 3 GiB on GPU and two copies plus 2 GiB on the host during
loading. Local disk allows twice the download plus 2 GiB. The pilot
measures actual usage. All GPU and RAM figures below are in GiB.

| Preset | Weight file | T4 GPU / host | L4 GPU / host | VM disk |
| --- | ---: | ---: | ---: | ---: |
| [135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/commit/12fd25f77366fa6b3b4b768ec3050bf629380bac) | 269 MB | 3.6 / 3.1 | 3.3 / 2.6 | 2.6 GiB |
| [360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/commit/a10cc1512eabd3dde888204e902eca88bddb4951) | 724 MB | 4.4 / 4.7 | 3.7 / 3.4 | 3.4 GiB |
| [1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/commit/31b70e2e869a7173562077fd711b654946d38674) | 3.42 GB | 9.4 / 14.8 | 6.2 / 8.4 | 8.4 GiB |

Keep room in Drive for adapter checkpoints, optimizer state, summaries and
the archive. Check the cloud quota directly. The system figure for a mounted
filesystem may be inaccurate. Temporary source, packages and model files stay
under `/content/laglens/`. A new VM rebuilds them. A surviving VM reuses
verified model files. [Hub snapshot filtering](https://huggingface.co/docs/huggingface_hub/v0.34.4/en/guides/download)
restricts downloads to safetensors and tokenizer/config files. The notebook checks
the weight SHA-256 and Git blob IDs, then runs model code offline with remote
code disabled.

A separate [virtual environment](https://docs.python.org/3/library/venv.html)
inherits the host PyTorch/CUDA stack. It pins
[Transformers 4.48.3 and compatible dependencies](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/dependency_versions_table.py)
and disables optional torchvision imports in its text-only subprocess.
A failed setup or mismatched checksum is a reason to try a fresh runtime
before resuming the same Drive run.

## Rebuild and check locally

Run these from the LagLens project root with Python 3.10+, NumPy and PyTorch.
The builder embeds the package's Python modules except the separate local
and serving tools. The notebook verifies the compressed bundle and the
extracted files before launching a stage.

```sh
python tools/build_notebook.py
python tools/build_notebook.py --check
for notebook in LagLens Scale Ablations
do
  python tools/build_notebook.py --notebook "$notebook" --smoke runs/notebook-test
done
LAGLENS_SMOKE_REPORT_ONLY=1 python tools/build_notebook.py --notebook Ablations --smoke runs/notebook-test
```

The offline test executes the exact saved cells with a tiny synthetic CPU
policy, a local Drive substitute, two seeds and six steps per run. It skips
dependency installation, network access and model downloads. Repeat the
smoke loop to check completed-run reuse. The training builder leaves
Serving untouched. Run its separate builder in `tools/build_serving.py`.
These offline checks test orchestration.
The real model still needs a GPU pilot in Colab.
