"""Exercise the native buffer contract without installing a GPU wheel."""
import ctypes
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from large.gguf import Scorer


class ScorerTests(unittest.TestCase):
    def setUp(self):
        # One mutable C buffer overwritten on every eval, as in llama.cpp.
        self.buffer = (ctypes.c_float * 2047)(*range(2047))
        self.api = Mock(__version__="fixture")
        self.api.llama_print_system_info.return_value = b"CPU"
        self.api.llama_get_logits_ith.return_value = ctypes.cast(
            self.buffer, ctypes.POINTER(ctypes.c_float))
        self.model = self.api.Llama.return_value
        self.model.n_ctx.return_value = 16
        self.model.n_vocab.return_value = 2047
        self.model.tokenize.side_effect = self.encode
        self.model.detokenize.side_effect = lambda tokens: b"Reply:" + {
            5: b"", 7: b" A", 9: b" B"}[tokens[-1]]
        self.enter_patch = patch.dict(sys.modules, {"llama_cpp": self.api})
        self.enter_patch.start()
        self.addCleanup(self.enter_patch.stop)

    @staticmethod
    def encode(raw, *, add_bos, special):
        if add_bos or special:
            raise AssertionError("Unexpected special tokens")
        return {b"Reply:": [4, 5], b"Reply: A": [4, 5, 7], b"Reply: B": [4, 5, 9]}[raw]

    def scorer(self):
        scorer = Scorer("fixture", gpu=False)
        self.addCleanup(scorer.close)
        return scorer

    def test_final_token_raw_logits_uniform_probes_and_buffer_lifetime(self):
        scorer = self.scorer()
        row, count = scorer.score("Reply:")
        self.model.reset.assert_called_once_with()
        self.model.eval.assert_called_once_with([4, 5])
        self.api.llama_get_logits_ith.assert_called_once_with(self.model.ctx, -1)
        self.assertEqual(count, 2)
        self.buffer[7] = -15
        self.assertEqual(scorer.score("Reply:")[0][0].item(), -15)
        self.assertEqual(self.model.reset.call_count, 2)
        torch.testing.assert_close(row, torch.tensor([7., 9., *range(0, 2047, 2)]))
        scorer.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            scorer.score("Reply:")

    def test_rejects_retokenized_prefix_and_wrong_suffix_bytes(self):
        scorer = self.scorer()
        for changed in ([4, 6, 7], [4, 5, 7, 7], [4, 5, 9]):
            self.model.tokenize.side_effect = [[4, 5], changed]
            with self.assertRaisesRegex(ValueError, "continuation"):
                scorer.score("Reply:")
        self.model.eval.assert_not_called()

    def test_rejects_nan_and_null_pointer(self):
        scorer = self.scorer()
        self.buffer[0] = float("nan")
        with self.assertRaises(FloatingPointError):
            scorer.score("Reply:")
        self.api.llama_get_logits_ith.return_value = None
        with self.assertRaisesRegex(RuntimeError, "No logits"):
            scorer.score("Reply:")

    def test_gpu_selection_never_silently_retries_cpu(self):
        self.api.llama_supports_gpu_offload.return_value = False
        with patch("large.gguf._gpu_mib", return_value=100):
            with self.assertRaisesRegex(RuntimeError, "GPU offload"):
                Scorer("fixture")
        self.model.close.assert_called_once_with()
        self.model.close.reset_mock()
        self.api.llama_supports_gpu_offload.return_value = True
        with patch("large.gguf._gpu_mib", return_value=100):
            with self.assertRaisesRegex(RuntimeError, "GPU memory"):
                Scorer("fixture")
        self.model.close.assert_called_once_with()
