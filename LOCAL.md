# Measure two-turn inference on a CPU

This loopback server runs a fixed causal language model and the same
[parcel lookup client](SERVING.md) used for the vLLM probe. Each group makes
one request for lookup calls, waits for its tool, then makes a second
request for answers. This isolates a real serving workload from the learner.

## Start the server

From the LagLens directory, install the optional model dependencies and point
the server to a local directory containing the tokenizer, configuration and
safetensors weights. The example uses a pinned
[SmolLM2-135M-Instruct revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/commit/12fd25f77366fa6b3b4b768ec3050bf629380bac).
Skip the download command if the files are already available.

```sh
python -m pip install -e '.[lm]'
python -c 'from huggingface_hub import snapshot_download; snapshot_download(
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
    allow_patterns=["*.json", "*.txt", "model.safetensors"],
    local_dir="runs/smol-135m")'
python -m laglens.local --model runs/smol-135m --port 8000 --threads 4
```

The server loads local files only, disables remote model code and runs FP32
inference. It listens on `127.0.0.1` and has no authentication. Keep it on
loopback. The alias `local` keeps the filesystem path out of the trace.
Record the checkpoint revision, CPU, library versions and thread count next
to the experiment. Stop the server with Ctrl+C when finished.

## Run the probe

In a second terminal, check readiness and warm up the model. Then compare
equal tool times with a 750 ms delay on each lane in turn.

```sh
curl -fsS http://127.0.0.1:8000/health
python -m laglens.serve --model local --pairs 1 --group-size 2 --concurrency 2 \
  --out runs/local-warm.jsonl

run_local_probe() {
  if [ -e "runs/local-$1.json" ] || [ -e "runs/local-$1.jsonl" ]; then
    echo "Output exists for $1" >&2
    return 1
  fi
  python -m laglens.serve --model local --pairs 8 --group-size 2 --concurrency 4 \
    --order-seed 11 --delay-a-ms "$2" --delay-b-ms "$3" \
    --out "runs/local-$1.jsonl" > "runs/local-$1.json"
}
run_local_probe equal 0 0
run_local_probe A 750 0
run_local_probe B 0 750
```

Use a fresh output prefix for another measurement. Compare the JSON summaries
for generated tokens per second, per-lane latency and exact-match accuracy.
Inspect the JSONL rows for truncation and failed calls. With eight groups per
lane, p95 is the largest observed duration. It gives little information about
the tail under sustained load.

To explore a hypothetical 100 ms update and a three-version cutoff, run
`python -m laglens.schedule runs/local-B.jsonl --workers 4 --cap 3 --step-ms 100`.
The learner in this calculation replays fixed measured durations. A different
admission policy can change real queueing and batch composition.

## What the server counts

The [worker](laglens/local.py) gathers up to four requests over 2 ms. It
left-pads the choices, processes their prompts together, then reuses the
attention key and value cache for each generated token. For Llama models
it computes vocabulary logits only at the last position. Finished rows stay
in the batch until its longest sequence ends. There is no cross-batch cache.

- Each request allows up to 8 choices, 160 input tokens per prompt and 32
  generated tokens per choice. The server accepts bodies up to 32 KiB and
  queues up to 32 requests. It implements the subset of non-streaming
  `/v1/completions` used by the client.
- Sampling uses one random generator per choice, seeded with eight times
  the request seed plus its zero-based choice index. Temperature zero uses
  greedy decoding. Newline or end-of-sequence gives a `stop` finish. Hitting
  the token cap gives `length`.
- API usage counts each supplied prompt once, even when the model processes
  its tokens in multiple choice rows. Completion counts include sampled
  termination tokens. Neither count includes padding or work on finished
  rows. The resulting throughput measures useful API output across the
  whole probe, including HTTP, batching and tool waits.
