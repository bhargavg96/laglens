"""Frozen plain-completion features from one local GGUF and a single context.

Imports for the scoring stack are lazy so notebook setup can read the pins
before the isolated environment exists. No chat template or sampling is used.
"""
import subprocess


# Linux x86-64, glibc >= 2.35. The cu124 wheel supplies the native inference
# backend independently of PyTorch, which only handles CPU tensors here.
REQUIREMENTS = [
    "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu124/"
    "llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl"
    "#sha256=af5295fbc6d88875830ad22c04cfec6d2dd505f4f8fcb2e52a1a30e718525955",
    "numpy==1.26.4",
    "diskcache==5.6.3",
    "jinja2==3.1.6",
    "typing-extensions==4.15.0",
    "huggingface_hub==0.36.0",
]

GGUF = {
    "4B": {
        "repo": "unsloth/Qwen3.5-4B-GGUF",
        "revision": "e87f176479d0855a907a41277aca2f8ee7a09523",
        "filename": "Qwen3.5-4B-Q4_K_M.gguf",
        "sha256": "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        "bytes": 2740937888,
    },
    "9B": {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "revision": "3885219b6810b007914f3a7950a8d1b469d598a5",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "sha256": "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
        "bytes": 5680522464,
    },
    "20B": {
        "repo": "ggml-org/gpt-oss-20b-GGUF",
        "revision": "41e8a94d15d62070b36cf4553a0250717ecf46b8",
        "filename": "gpt-oss-20b-MXFP4.gguf",
        "sha256": "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
        "bytes": 12109566624,
    },
    "35B": {
        "repo": "unsloth/Qwen3.6-35B-A3B-GGUF",
        "revision": "a483e9e6cbd595906af30beda3187c2663a1118c",
        "filename": "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
        "sha256": "1b715841683f960bd9a49f008181bd910ee169b78d4cf465b6fde7f4d929ff99",
        "bytes": 16600710112,
    },
}


def _gpu_mib():
    """Check for accidental CPU fallback on the single-GPU notebook runtime."""
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    ).splitlines()
    if len(lines) != 1:
        raise RuntimeError("Expected one NVIDIA GPU for GGUF scoring")
    return int(lines[0])


class Scorer:
    """Serial scorer. Each history starts from an empty model state."""

    def __init__(self, path, gpu=True):
        import llama_cpp
        import numpy as np

        self._api = llama_cpp
        self._choices = None
        print("llama-cpp-python", llama_cpp.__version__,
              llama_cpp.llama_print_system_info().decode(errors="replace"), flush=True)
        if gpu:
            before = _gpu_mib()
        self._model = llama_cpp.Llama(
            model_path=str(path), n_gpu_layers=-1 if gpu else 0, offload_kqv=gpu,
            op_offload=gpu, n_ctx=256, n_batch=128, n_ubatch=128,
            n_threads=2, n_threads_batch=2, logits_all=False, verbose=False,
        )
        try:
            if gpu:
                after = _gpu_mib()
                print(f"Requested all layers on GPU. VRAM used {before} -> {after} MiB", flush=True)
                self.gpu_mib = dict(before=before, after=after)
                if not llama_cpp.llama_supports_gpu_offload():
                    raise RuntimeError("GPU offload unavailable. Check the CUDA wheel and driver.")
                if after <= before:
                    raise RuntimeError("No GPU memory increase while loading the GGUF")
            self._vocab = self._model.n_vocab()
            if self._vocab < 1024:
                raise ValueError("Expected at least 1024 vocabulary entries")
            self._probes = np.arange(1024, dtype=np.int64) * (self._vocab - 1) // 1023
            print("GGUF loaded", self._model.metadata.get("general.architecture"),
                  "vocabulary", self._vocab, "context", self._model.n_ctx(), flush=True)
        except BaseException:
            self.close()
            raise

    def _tokens(self, prompt):
        model = self._model
        raw = prompt.encode("utf-8")
        prefix = model.tokenize(raw, add_bos=False, special=False)
        if not prefix or len(prefix) > model.n_ctx():
            raise ValueError(f"Prompt length {len(prefix)} outside 1..{model.n_ctx()}")
        choices = []
        for suffix in (b" A", b" B"):
            full = model.tokenize(raw + suffix, add_bos=False, special=False)
            if (full[:-1] != prefix or not 0 <= full[-1] < self._vocab
                    or model.detokenize(full) != model.detokenize(prefix) + suffix):
                raise ValueError(f"Expected one exact continuation token for {suffix!r}")
            choices.append(full[-1])
        if choices[0] == choices[1] or self._choices not in (None, choices):
            raise ValueError("Expected distinct, stable A/B token IDs")
        if self._choices is None:
            self._choices = choices
            print("Action IDs for ' A' and ' B'", choices, flush=True)
        return prefix

    def score(self, prompt: str):
        """Return a detached [A, B, 1024 probes] float32 CPU row and prefill length."""
        import numpy as np
        import torch

        model = self._model
        if model is None:
            raise RuntimeError("Scorer is closed")
        tokens = self._tokens(prompt)
        # reset clears recurrent/hybrid state. eval discards KV from position 0.
        model.reset()
        model.eval(tokens)
        ptr = self._api.llama_get_logits_ith(model.ctx, -1)
        if not ptr:
            raise RuntimeError("No logits for the final prompt token")
        logits = np.ctypeslib.as_array(ptr, shape=(self._vocab,))
        # The C buffer is borrowed until the next decode. np.take owns its copy.
        values = np.take(logits, np.concatenate((self._choices, self._probes)))
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite GGUF action or probe logits")
        return torch.from_numpy(values), len(tokens)

    def close(self):
        if self._model is not None:
            self._model.close()
            self._model = None
