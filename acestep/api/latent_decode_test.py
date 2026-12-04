"""Capture-to-decode contract tests using a deterministic tiny decoder fixture."""

import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import soundfile as sf
import torch
import torchaudio

from acestep.api.latent_capture import capture_latents
from acestep.api.latent_decode import decode_archive
from acestep.core.generation.handler.vae_decode_chunks import VaeDecodeChunksMixin
from acestep.latent_archive import read_archive


class FixtureVae(torch.nn.Module):
    """Tiny context-free decoder, not a trained music model."""

    def __init__(self):
        """Initialize one deterministic scale weight."""
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1))

    def decode(self, inputs):
        """Map fixed latent channels to stereo at the runtime's 25 Hz clock."""
        return SimpleNamespace(sample=(inputs[:, :2] * self.scale).repeat_interleave(1920, -1))


class Host(VaeDecodeChunksMixin):
    """Minimal handler with real tiling but no sampler or language model."""

    def __init__(self):
        """Initialize a fixture VAE and the required decode context."""
        self.vae = FixtureVae()
        self.use_mlx_vae = True
        self.disable_tqdm = True
        self.sample_rate = 48000

    def _load_model_context(self, name):
        """Return a no-op context representing a resident tiny fixture."""
        return nullcontext()


class LatentDecodeTests(unittest.TestCase):
    """Ensure decoding never changes the source latents or calls generation."""

    def setUp(self):
        """Capture a genuine tensor/float-WAV fixture in isolated storage."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = patch.dict(
            os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": str(self.root / "archives")}
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.host = Host()
        self.latents = torch.linspace(-1, 1, 20 * 64).reshape(1, 20, 64)
        self.audio = self.host.vae.decode(self.latents.transpose(1, 2)).sample[0].detach()
        path = self.root / "original.wav"
        sf.write(path, self.audio.numpy().T, 48000, subtype="FLOAT")
        self.result = SimpleNamespace(
            extra_outputs={"pred_latents": self.latents},
            audios=[
                {
                    "tensor": self.audio,
                    "path": str(path),
                    "sample_rate": 48000,
                    "params": {"seed": 42},
                }
            ],
        )
        self.request = SimpleNamespace(
            retain_latents=True, model="fixture", inference_steps=8, use_tiled_decode=True
        )
        self.manifest = capture_latents(self.result, self.host, self.request)[0]
        self.decode = SimpleNamespace(
            latent_archive_id=self.manifest["archive_id"],
            latent_sha256=self.manifest["sha256"],
            decode_mode="full",
            decode_device="cpu",
            decode_precision="float32",
            decode_chunk_size=16,
            decode_overlap=4,
        )

    def test_full_and_tiled_reproduce_fixture_with_original_clock(self):
        """Both decode modes use the exact tensor without changing it via generation."""
        for mode in ("full", "tiled"):
            self.decode.decode_mode = mode
            result = decode_archive(self.host, self.decode, str(self.root), "fixture", lambda p: p)
            audio, sr = torchaudio.load(result["raw_audio_paths"][0])
            self.assertEqual(sr, 48000)
            self.assertTrue(torch.equal(audio, self.audio))
            self.assertFalse(result["latent_decode"]["diffusion_executed"])
            self.assertFalse(result["latent_decode"]["lm_executed"])
            self.assertTrue(self.host.use_mlx_vae)
        manifest, _ = read_archive(self.manifest["archive_id"])
        self.assertEqual(manifest, self.manifest)

    def test_mismatched_decoder_is_rejected(self):
        """Re-rendering requires exact decoder weights/code, not just a model label."""
        with torch.no_grad():
            self.host.vae.scale.add_(0.01)
        with self.assertRaisesRegex(ValueError, "DECODER_MISMATCH"):
            decode_archive(self.host, self.decode, str(self.root), "fixture", str)

    def test_restore_vae_state_after_decode_failure(self):
        """Explicit fp32 experiments restore dtype/device/backend even on failure."""
        with patch.object(self.host.vae, "decode", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                decode_archive(self.host, self.decode, str(self.root), "fixture", str)
        self.assertTrue(self.host.use_mlx_vae)
        self.assertEqual(next(self.host.vae.parameters()).dtype, torch.float32)

    def test_float32_comparison_restores_native_half_parameters(self):
        """A precision comparison must not alter the resident model for subsequent jobs."""
        self.host.vae.half()
        self.manifest = capture_latents(self.result, self.host, self.request)[0]
        self.decode.latent_archive_id = self.manifest["archive_id"]
        self.decode.latent_sha256 = self.manifest["sha256"]
        decode_archive(self.host, self.decode, str(self.root), "fixture", str)
        self.assertEqual(next(self.host.vae.parameters()).dtype, torch.float16)
        self.assertTrue(self.host.use_mlx_vae)

    def test_explicit_tiling_fails_instead_of_changing_context_after_oom(self):
        """A comparison must not silently become full/CPU/adaptively smaller decode."""
        self.decode.decode_mode = "tiled"
        with patch.object(
            self.host,
            "_tiled_decode_offload_cpu",
            side_effect=torch.cuda.OutOfMemoryError("fixture OOM"),
        ):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                decode_archive(self.host, self.decode, str(self.root), "fixture", str)
        self.assertTrue(self.host.use_mlx_vae)

    def test_float32_refuses_lossy_conversion_of_native_double_parameters(self):
        """A temporary precision comparison must not discard original model precision."""
        self.host.vae.double()
        manifest = capture_latents(self.result, self.host, self.request)[0]
        self.decode.latent_archive_id = manifest["archive_id"]
        self.decode.latent_sha256 = manifest["sha256"]
        with self.assertRaisesRegex(ValueError, "DECODE_PRECISION_UNSUPPORTED"):
            decode_archive(self.host, self.decode, str(self.root), "fixture", str)
        self.assertEqual(next(self.host.vae.parameters()).dtype, torch.float64)

    def test_normalization_matches_generation_before_clock_crop(self):
        """A cropped decoder tail must not silently change the original peak policy."""
        extra = torch.full((1, 2, 10), 2.0)
        full = torch.cat((self.audio.unsqueeze(0), extra), dim=-1)
        with patch.object(self.host.vae, "decode", return_value=SimpleNamespace(sample=full)):
            result = decode_archive(self.host, self.decode, str(self.root), "fixture", str)
        audio, _ = torchaudio.load(result["raw_audio_paths"][0])
        self.assertTrue(torch.equal(audio, self.audio / 2))
        self.assertEqual(sf.info(result["raw_audio_paths"][0]).subtype, "FLOAT")

    def test_original_normalization_and_fades_are_preserved(self):
        """A re-decode comparison should not quietly remove the original delivery treatment."""
        from acestep.audio_utils import apply_fade, normalize_audio

        self.result.audios[0]["params"].update(
            enable_normalization=True,
            normalization_db=-3.0,
            fade_in_duration=0.01,
            fade_out_duration=0.02,
        )
        manifest = capture_latents(self.result, self.host, self.request)[0]
        self.decode.latent_archive_id = manifest["archive_id"]
        self.decode.latent_sha256 = manifest["sha256"]
        result = decode_archive(self.host, self.decode, str(self.root), "fixture", str)
        actual, _ = torchaudio.load(result["raw_audio_paths"][0])
        expected = apply_fade(normalize_audio(self.audio, -3.0), 480, 960)
        self.assertTrue(torch.equal(actual, expected))

    def test_default_capture_path_does_not_inspect_or_load_models(self):
        """Capture remains opt-in and does not change ordinary generation."""
        self.request.retain_latents = False
        self.assertEqual(capture_latents(None, None, self.request), [])

    def test_missing_latents_fails_instead_of_silently_discarding_request(self):
        """Save-memory compatibility must never become silent loss of requested artifacts."""
        self.result.extra_outputs = {}
        with self.assertRaisesRegex(ValueError, "LATENTS_UNAVAILABLE"):
            capture_latents(self.result, self.host, self.request)


if __name__ == "__main__":
    unittest.main()
