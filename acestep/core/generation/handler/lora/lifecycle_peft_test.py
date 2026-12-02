"""Real-PEFT regressions for restoring an unadapted decoder without model downloads."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from acestep.core.generation.handler.lora import lifecycle
from acestep.core.generation.handler.lora_manager import LoraManagerMixin


class _Decoder(nn.Module):
    """Tiny decoder with an observable adapter target."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(2, 2, bias=False)
        nn.init.constant_(self.q_proj.weight, 0.25)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the target layer output."""
        return self.q_proj(inputs)


class _Handler(LoraManagerMixin):
    """Use the actual runtime lifecycle, registry and status on a tiny decoder."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(decoder=_Decoder())
        self.device = "cpu"
        self.dtype = torch.float32
        self.quantization = None
        self._base_decoder = None
        self.lora_loaded = False
        self.use_lora = False
        self.lora_scale = 1.0


class PeftRestorationTests(unittest.TestCase):
    """Adapter removal must restore outputs and structure, not merely status flags."""

    def setUp(self) -> None:
        """Retain a real base state and a handler with no external dependencies."""
        self.handler = _Handler()
        decoder = self.handler.model.decoder
        self.inputs = torch.ones(1, 2)
        self.expected = decoder(self.inputs).detach().clone()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def _adapt(self, name: str, value: float) -> None:
        """Inject nonzero real PEFT weights and prove their output effect."""
        adapter = get_peft_model(
            _Decoder(),
            LoraConfig(r=1, lora_alpha=1, target_modules=["q_proj"]),
        )
        with torch.no_grad():
            for key, parameter in adapter.named_parameters():
                if "lora_" in key:
                    parameter.fill_(value)
        path = Path(self.directory.name) / name
        adapter.save_pretrained(path)
        message = self.handler.add_lora(str(path), adapter_name=name)
        self.assertIn("loaded from", message)
        status = self.handler.get_lora_status()
        self.assertEqual(status["adapters"], [name])
        self.assertEqual(status["active_adapter"], name)
        self.assertFalse(torch.equal(
            self.handler.model.decoder(self.inputs), self.expected,
        ))
        delta = self.handler.model.decoder(self.inputs).detach() - self.expected
        for strength in (0.7, 0.0, 1.0):
            message = self.handler.set_lora_scale(name, strength)
            self.assertIn("LoRA scale", message)
            self.assertEqual(self.handler.get_lora_status()["scales"], {name: strength})
            torch.testing.assert_close(
                self.handler.model.decoder(self.inputs), self.expected + strength * delta,
            )

    def _assert_clean(self) -> None:
        """Check exact base outputs, ordinary layers and cleared residency flags."""
        self.assertTrue(torch.equal(
            self.handler.model.decoder(self.inputs), self.expected,
        ))
        self.assertIsInstance(self.handler.model.decoder.q_proj, nn.Linear)
        self.assertFalse(any(
            "lora_" in name for name, _ in self.handler.model.decoder.named_parameters()
        ))
        self.assertFalse(self.handler.lora_loaded)
        self.assertFalse(self.handler.use_lora)
        self.assertFalse(hasattr(self.handler.model.decoder, "peft_config"))
        self.assertEqual(self.handler.get_lora_status()["adapters"], [])

    def test_adapter_base_adapter_base_restores_exact_outputs(self) -> None:
        """Loading a different adapter after unload cannot retain the previous adapter."""
        for name, value in (("first", 1.0), ("second", 0.5)):
            with self.subTest(adapter=name):
                self._adapt(name, value)
                message = lifecycle.unload_lora(self.handler)
                self.assertIn("using base model", message)
                self._assert_clean()

    def test_removing_last_adapter_restores_unwrapped_base(self) -> None:
        """The single-adapter removal path must also remove empty PEFT tuner layers."""
        self._adapt("selected", 1.0)
        message = lifecycle.remove_lora(self.handler, "selected")
        self.assertIn("using base model", message)
        self._assert_clean()

    def test_incompatible_backup_cannot_report_successful_restoration(self) -> None:
        """A missing base weight must fail before clearing the adapter status."""
        self._adapt("selected", 1.0)
        self.handler._base_decoder = {}
        message = lifecycle.unload_lora(self.handler)
        self.assertIn("Failed to unload", message)
        self.assertTrue(self.handler.lora_loaded)


if __name__ == "__main__":
    unittest.main()
