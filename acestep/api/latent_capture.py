"""Preserve only required per-song latents and their generation/decode provenance."""

from __future__ import annotations

import os
from pathlib import Path

from acestep.latent_archive import archive_root, file_sha256, save_archive
from acestep.latent_identity import decoder_identity


def capture_latents(result, handler, req, model_name=None) -> list[dict]:
    """Capture a successful generation batch when explicitly requested."""
    if not getattr(req, "retain_latents", False):
        return []
    archive_root()
    latents = result.extra_outputs.get("pred_latents")
    if latents is None or len(latents) != len(result.audios):
        raise ValueError("LATENTS_UNAVAILABLE: enable the latent-aware runtime before generation")
    identity = decoder_identity(handler)
    records = []
    for index, audio in enumerate(result.audios):
        parameters = audio.get("params", {})
        tensor = audio["tensor"]
        path = Path(audio["path"])
        records.append(
            save_archive(
                latents[index : index + 1],
                {
                    "decoder": identity,
                    "sample_rate": audio["sample_rate"],
                    "frame_count": tensor.shape[-1],
                    "channels": tensor.shape[-2],
                    "source_audio_sha256": file_sha256(path),
                    "generation": {
                        "model": model_name or req.model,
                        "requested_model": req.model,
                        "seed": parameters.get("seed"),
                        "prompt": parameters.get("caption", getattr(req, "prompt", "")),
                        "lyrics": parameters.get("lyrics", getattr(req, "lyrics", "")),
                        "inference_steps": parameters.get("inference_steps", req.inference_steps),
                        "runtime_revision": os.environ.get("ACESTEP_RUNTIME_REVISION"),
                        "adapter": getattr(handler, "_lora_active_adapter", None),
                        "adapter_scale": getattr(handler, "lora_scale", None),
                        "adapter_enabled": bool(getattr(handler, "use_lora", False)),
                        "adapter_weights_hash": parameters.get("lora_weights_hash"),
                    },
                    "waveform_processing": {
                        "enable_normalization": parameters.get("enable_normalization", False),
                        "normalization_db": parameters.get("normalization_db", -1.0),
                        "fade_in_duration": parameters.get("fade_in_duration", 0.0),
                        "fade_out_duration": parameters.get("fade_out_duration", 0.0),
                    },
                    "original_decode": {
                        "loaded_parameter_device": str(next(handler.vae.parameters()).device),
                        "loaded_parameter_dtype": str(next(handler.vae.parameters()).dtype),
                        "requested_tiling": req.use_tiled_decode,
                        "mlx_vae_enabled": bool(getattr(handler, "use_mlx_vae", False)),
                        "effective_decode_settings_recorded": False,
                    },
                },
            )
        )
    return records
