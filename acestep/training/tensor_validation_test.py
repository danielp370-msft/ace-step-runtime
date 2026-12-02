"""Regressions for masked FP16 conditioning and invalid training losses."""

import unittest
from types import SimpleNamespace

import torch

from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
from acestep.training.tensor_validation import finite_conditioning, validate_training_loss


class TensorValidationTests(unittest.TestCase):
    """Preserve valid conditioning without propagating invalid padding."""

    def test_preprocessing_clears_nonfinite_masked_rows(self):
        hidden = torch.tensor([[[1.0, 2.0], [float("nan"), float("inf")]]])
        mask = torch.tensor([[True, False]])
        model = SimpleNamespace(encoder=lambda **kwargs: (hidden, mask))
        actual, actual_mask = run_encoder(
            model, None, None, None, None, "cpu", torch.float32
        )
        torch.testing.assert_close(actual, torch.tensor([[[1.0, 2.0], [0.0, 0.0]]]))
        self.assertIs(actual_mask, mask)
        self.assertTrue(torch.isnan(hidden[0, 1, 0]))

    def test_nonfinite_valid_conditioning_is_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Non-finite valid conditioning"):
                    finite_conditioning(torch.tensor([[[value]]]), torch.tensor([[1.0]]))

    def test_finite_loss_is_accepted_and_nonfinite_loss_is_rejected(self):
        validate_training_loss(torch.tensor(1.25))
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Non-finite training loss"):
                    validate_training_loss(torch.tensor(value))


if __name__ == "__main__":
    unittest.main()
