"""Decoder weight and implementation fingerprints for faithful latent re-rendering."""

from __future__ import annotations

import hashlib
import inspect
import json
from importlib.metadata import version
from pathlib import Path

import torch


def decoder_identity(handler) -> dict:
    """Fingerprint actual VAE weights and implementation, independent of device/dtype."""
    weights = hashlib.sha256()
    for name, value in sorted(handler.vae.state_dict().items()):
        # Exact floating-value canonicalization permits native/fp32 comparison of the
        # same stored parameters, without depending on their current placement.
        tensor = value.detach().cpu().to(torch.float64).contiguous()
        weights.update(name.encode() + b"\0" + str(list(tensor.shape)).encode() + b"\0")
        weights.update(tensor.numpy().tobytes())
    paths = [
        Path(__file__).parent / "core/generation/handler/vae_decode.py",
        Path(__file__).parent / "core/generation/handler/vae_decode_chunks.py",
        Path(__file__).parent / "api/latent_decode.py",
        Path(__file__).parent / "audio_utils.py",
    ]
    implementation = inspect.getsourcefile(type(handler.vae))
    if not implementation:
        raise ValueError("DECODER_IDENTITY_UNAVAILABLE: VAE implementation has no source file")
    paths.append(Path(implementation))
    code = hashlib.sha256()
    for path in paths:
        code.update(path.name.encode() + b"\0" + path.read_bytes())
    return {
        "weights_sha256": weights.hexdigest(),
        "code_sha256": code.hexdigest(),
        "class": type(handler.vae).__module__ + "." + type(handler.vae).__qualname__,
        "config_sha256": hashlib.sha256(
            json.dumps(
                dict(getattr(handler.vae, "config", {})),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        "torch_version": version("torch"),
        "diffusers_version": version("diffusers"),
    }
