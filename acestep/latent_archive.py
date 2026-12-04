"""Atomic, portable latent archives with byte integrity and no pickle loading."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
import zipfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ARCHIVE_SCHEMA = "ace-step.latent-archive.v1"
MAX_TENSOR_BYTES = 64 * 1024 * 1024


def validate_manifest(manifest: object, archive_id: str) -> dict:
    """Validate bounded tensor metadata before any model or tensor allocation."""
    if not isinstance(manifest, dict):
        raise ValueError("LATENT_ARCHIVE_INVALID: manifest must be an object")
    shape = manifest.get("shape")
    if (
        manifest.get("schema") != ARCHIVE_SCHEMA
        or manifest.get("archive_id") != archive_id
        or manifest.get("tensor_file") != "latents.safetensors"
        or not isinstance(manifest.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["sha256"])
        or type(manifest.get("size_bytes")) is not int
        or not 1 <= manifest["size_bytes"] <= MAX_TENSOR_BYTES
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or shape[0] != 1
        or shape[-1] != 64
        or not 1 <= shape[1] <= 15000
        or manifest.get("dtype")
        not in {"torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"}
    ):
        raise ValueError("LATENT_ARCHIVE_INVALID: manifest has invalid tensor metadata")
    return manifest


def archive_root() -> Path:
    """Return the explicitly configured durable archive root, or fail closed."""
    value = os.environ.get("ACESTEP_LATENT_ARCHIVE_DIR", "")
    if not value:
        raise ValueError("LATENT_ARCHIVE_DISABLED: set ACESTEP_LATENT_ARCHIVE_DIR")
    root = Path(value).expanduser()
    if not root.is_absolute() or root == Path("/") or root.is_symlink():
        raise ValueError("LATENT_ARCHIVE_CONFIG: use an absolute non-symlink directory")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("LATENT_ARCHIVE_CONFIG: archive directory must be owned and mode 0700")
    return root


def file_sha256(path: Path) -> str:
    """Hash a regular file without reading its whole content into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_archive(archive_id: str, expected_sha256: str | None = None) -> tuple[dict, Path]:
    """Verify a committed manifest and tensor before export or decode."""
    if not re.fullmatch(r"latent_[0-9a-f]{32}", archive_id):
        raise ValueError("LATENT_ID_INVALID: use an archive ID returned by generation")
    folder = archive_root() / archive_id
    manifest_path, tensor_path = folder / "manifest.json", folder / "latents.safetensors"
    if folder.is_symlink() or any(p.is_symlink() for p in (manifest_path, tensor_path)):
        raise ValueError("LATENT_ARCHIVE_INVALID: symbolic links are not supported")
    if manifest_path.stat().st_size > 65536 or tensor_path.stat().st_size > MAX_TENSOR_BYTES:
        raise ValueError("LATENT_ARCHIVE_INVALID: archive exceeds its size budget")
    manifest = validate_manifest(json.loads(manifest_path.read_text()), archive_id)
    if (
        manifest.get("schema") != ARCHIVE_SCHEMA
        or manifest.get("archive_id") != archive_id
        or manifest.get("tensor_file") != "latents.safetensors"
        or tensor_path.stat().st_size != manifest.get("size_bytes")
        or file_sha256(tensor_path) != manifest.get("sha256")
        or (expected_sha256 is not None and manifest["sha256"] != expected_sha256)
    ):
        raise ValueError("LATENT_INTEGRITY_FAILED: restore the verified original archive")
    return manifest, tensor_path


def save_archive(latents: torch.Tensor, metadata: dict) -> dict:
    """Commit a per-song tensor and manifest together, then publish a portable ZIP."""
    if (
        latents.ndim != 3
        or latents.shape[0] != 1
        or latents.shape[-1] != 64
        or not 1 <= latents.shape[1] <= 15000
        or not latents.is_floating_point()
        or not torch.isfinite(latents).all()
    ):
        raise ValueError("LATENT_INVALID: expected finite [1, frames<=15000, 64] tensor")
    root = archive_root()
    archive_id = "latent_" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=root) as temporary:
        staging = Path(temporary)
        tensor_path = staging / "latents.safetensors"
        save_file({"pred_latents": latents.detach().cpu().contiguous()}, str(tensor_path))
        if tensor_path.stat().st_size > MAX_TENSOR_BYTES:
            raise ValueError("LATENT_INVALID: latent artifact exceeds 64 MiB")
        manifest = {
            **metadata,
            "schema": ARCHIVE_SCHEMA,
            "archive_id": archive_id,
            "tensor_file": tensor_path.name,
            "sha256": file_sha256(tensor_path),
            "size_bytes": tensor_path.stat().st_size,
            "shape": list(latents.shape),
            "dtype": str(latents.dtype),
        }
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if manifest_path.stat().st_size > 65536:
            raise ValueError("LATENT_ARCHIVE_INVALID: generation metadata exceeds 64 KiB")
        bundle = staging / "archive.zip"
        with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_STORED) as target:
            target.write(manifest_path, manifest_path.name)
            target.write(tensor_path, tensor_path.name)
        for path in (tensor_path, manifest_path, bundle):
            os.chmod(path, 0o600)
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        directory_fd = os.open(staging, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        os.rename(staging, root / archive_id)
    directory_fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return manifest


def load_latents(manifest: dict, tensor_path: Path) -> torch.Tensor:
    """Load verified non-pickle tensors and validate shape, dtype and finiteness."""
    tensors = load_file(str(tensor_path), device="cpu")
    tensor = tensors.get("pred_latents")
    if (
        set(tensors) != {"pred_latents"}
        or tensor is None
        or list(tensor.shape) != manifest["shape"]
        or str(tensor.dtype) != manifest["dtype"]
        or tensor.ndim != 3
        or tensor.shape[0] != 1
        or tensor.shape[-1] != 64
        or not 1 <= tensor.shape[1] <= 15000
        or not tensor.is_floating_point()
        or not torch.isfinite(tensor).all()
    ):
        raise ValueError("LATENT_INVALID: tensor does not match its saved manifest")
    return tensor
