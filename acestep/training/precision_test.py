"""Regression tests for T4 training AMP and unchanged accelerator paths."""

import unittest
from unittest.mock import patch

import torch

from acestep.training.precision import (
    select_compute_dtype,
    select_fabric_precision,
    select_parameter_dtype,
    use_fused_adamw,
)


class PrecisionTests(unittest.TestCase):
    """Native BF16 support, not CUDA presence, determines training precision."""

    def test_t4_uses_scaled_fp16(self):
        """Turing needs FP16 with AMP gradient scaling."""
        with patch("acestep.training.precision.cuda_supports_bfloat16", return_value=False):
            self.assertEqual(select_compute_dtype("cuda"), torch.float16)
            self.assertEqual(select_fabric_precision("cuda"), "16-mixed")
            self.assertEqual(select_parameter_dtype("cuda"), torch.float16)
            self.assertFalse(use_fused_adamw("cuda"))

    def test_native_bf16_is_preserved(self):
        """Ampere and newer retain their existing BF16 mode."""
        with patch("acestep.training.precision.cuda_supports_bfloat16", return_value=True):
            self.assertEqual(select_compute_dtype("cuda"), torch.bfloat16)
            self.assertEqual(select_fabric_precision("cuda"), "bf16-mixed")
            self.assertEqual(select_parameter_dtype("cuda"), torch.float32)
            self.assertTrue(use_fused_adamw("cuda"))

    def test_other_accelerators_are_unchanged(self):
        """The CUDA correction does not change CPU, MPS or XPU."""
        for device, dtype, precision in [
            ("cpu", torch.float32, "32-true"),
            ("mps", torch.float16, "16-mixed"),
            ("xpu", torch.bfloat16, "bf16-mixed"),
        ]:
            self.assertEqual(select_compute_dtype(device), dtype)
            self.assertEqual(select_fabric_precision(device), precision)
            self.assertEqual(select_parameter_dtype(device), torch.float32)
            self.assertFalse(use_fused_adamw(device))
