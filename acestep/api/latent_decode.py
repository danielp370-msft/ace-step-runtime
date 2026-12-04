"""Decode saved latents through a pinned VAE without LM or diffusion inference."""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import soundfile as sf
import torch

from acestep.latent_archive import load_latents, read_archive
from acestep.latent_identity import decoder_identity


def _waveform_processing(manifest: dict) -> dict:
    """Validate original post-decode processing without accepting fresh musical edits."""
    settings = manifest.get("waveform_processing", {})
    if not isinstance(settings, dict):
        raise ValueError("LATENT_ARCHIVE_INVALID: invalid waveform processing metadata")
    values = {
        "enable_normalization": settings.get("enable_normalization", False),
        "normalization_db": settings.get("normalization_db", -1.0),
        "fade_in_duration": settings.get("fade_in_duration", 0.0),
        "fade_out_duration": settings.get("fade_out_duration", 0.0),
    }
    if type(values["enable_normalization"]) is not bool or any(
        type(values[key]) not in (int, float)
        or not math.isfinite(values[key])
        or not low <= values[key] <= high
        for key, low, high in (
            ("normalization_db", -200, 100),
            ("fade_in_duration", 0, 600),
            ("fade_out_duration", 0, 600),
        )
    ):
        raise ValueError("LATENT_ARCHIVE_INVALID: invalid waveform processing controls")
    return values


def decode_archive(handler, req, output_dir: str, model_name: str, audio_url) -> dict:
    """Re-render exact archived latents; reject incompatible VAE identity before decoding."""
    manifest, tensor_path = read_archive(req.latent_archive_id, req.latent_sha256)
    processing = _waveform_processing(manifest)
    frames, channels, rate = (
        manifest.get("frame_count"),
        manifest.get("channels"),
        manifest.get("sample_rate"),
    )
    if (
        type(frames) is not int
        or type(channels) is not int
        or type(rate) is not int
        or not 1 <= channels <= 8
        or not 8000 <= rate <= 192000
        or not 1 <= frames <= math.ceil(manifest["shape"][1] * rate / 25)
        or not isinstance(manifest.get("decoder"), dict)
        or not isinstance(manifest.get("generation", {}), dict)
    ):
        raise ValueError("LATENT_ARCHIVE_INVALID: invalid decode clock/provenance")
    identity = decoder_identity(handler)
    if identity != manifest["decoder"]:
        raise ValueError("DECODER_MISMATCH: load the exact archived VAE weights and code")
    if manifest["sample_rate"] != handler.sample_rate:
        raise ValueError("DECODER_MISMATCH: loaded decoder has a different sample rate")
    latents = load_latents(manifest, tensor_path)
    original_mlx = handler.use_mlx_vae
    with handler._load_model_context("vae"):
        first = next(handler.vae.parameters())
        original_device, original_dtype = first.device, first.dtype
        device = torch.device("cpu") if req.decode_device == "cpu" else original_device
        dtype = torch.float32 if req.decode_precision == "float32" else original_dtype
        floating_dtypes = {
            value.dtype for value in handler.vae.state_dict().values() if value.is_floating_point()
        }
        if floating_dtypes != {original_dtype} or (
            original_dtype == torch.float64 and dtype == torch.float32
        ):
            raise ValueError(
                "DECODE_PRECISION_UNSUPPORTED: load a uniformly typed VAE; use native for float64"
            )
        try:
            handler.use_mlx_vae = False
            handler.vae.to(device=device, dtype=dtype)
            inputs = latents.transpose(1, 2).contiguous().to(device=device, dtype=dtype)
            with torch.inference_mode():
                if req.decode_mode == "full":
                    waveform = handler.vae.decode(inputs).sample
                else:
                    # Explicit CPU tiling avoids implicit MPS chunk reductions and
                    # reports exactly the context used by this decode operation.
                    if device.type == "mps":
                        raise ValueError(
                            "DECODE_DEVICE_UNSUPPORTED: choose cpu for explicit tiling"
                        )
                    # Do not use the adaptive wrapper: an OOM must fail instead
                    # of silently changing the requested comparison settings.
                    stride = req.decode_chunk_size - 2 * req.decode_overlap
                    waveform = handler._tiled_decode_offload_cpu(
                        inputs,
                        1,
                        inputs.shape[-1],
                        stride,
                        req.decode_overlap,
                        math.ceil(inputs.shape[-1] / stride),
                    )
                waveform = waveform.float().cpu()
        finally:
            try:
                handler.vae.to(device=original_device, dtype=original_dtype)
            finally:
                handler.use_mlx_vae = original_mlx
    if (
        waveform.ndim != 3
        or list(waveform.shape[:2]) != [1, channels]
        or waveform.shape[-1] < frames
        or not torch.isfinite(waveform).all()
    ):
        raise ValueError("DECODE_OUTPUT_INVALID: decoder output does not cover the original clock")
    peak = float(waveform.abs().max())
    waveform = waveform[..., :frames] / max(1.0, peak)
    from acestep.audio_utils import apply_fade, normalize_audio

    if processing["enable_normalization"] and processing["normalization_db"] <= 0:
        waveform = normalize_audio(waveform, processing["normalization_db"])
    if processing["fade_in_duration"] or processing["fade_out_duration"]:
        waveform = apply_fade(
            waveform[0],
            round(processing["fade_in_duration"] * handler.sample_rate),
            round(processing["fade_out_duration"] * handler.sample_rate),
        ).unsqueeze(0)
    path = Path(output_dir) / ("decode-" + uuid.uuid4().hex + ".wav")
    sf.write(str(path), waveform[0].numpy().T, handler.sample_rate, subtype="FLOAT")
    return {
        "audio_paths": [audio_url(str(path))],
        "raw_audio_paths": [str(path)],
        "dit_model": model_name,
        "status_message": "Latent decode completed",
        "metas": {
            "duration": frames / handler.sample_rate,
            "lyrics": manifest.get("generation", {}).get("lyrics", ""),
        },
        "lyrics": manifest.get("generation", {}).get("lyrics", ""),
        "lm_model": None,
        "latent_archives": [manifest],
        "latent_decode": {
            "archive_id": manifest["archive_id"],
            "sha256": manifest["sha256"],
            "decoder": identity,
            "mode": req.decode_mode,
            "device": str(device),
            "precision": str(dtype),
            "backend": "pytorch",
            "chunk_size": req.decode_chunk_size if req.decode_mode == "tiled" else None,
            "overlap": req.decode_overlap if req.decode_mode == "tiled" else None,
            "peak_normalization_divisor": max(1.0, peak),
            "waveform_processing": processing,
            "same_latents": True,
            "diffusion_executed": False,
            "lm_executed": False,
            "perceptual_improvement_verified": False,
        },
    }
