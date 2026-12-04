"""Explicit offline restoration of a verified portable archive; no model loading."""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from acestep.latent_archive import (
    MAX_TENSOR_BYTES,
    archive_root,
    file_sha256,
    load_latents,
    read_archive,
    validate_manifest,
)


def _verified_bundle(path: Path, expected_sha256: str, staging: Path) -> zipfile.ZipFile:
    """Open only the staged bytes whose digest matches the supplied bundle pin."""
    bundle = staging / "archive.zip"
    shutil.copyfile(path, bundle)
    if file_sha256(bundle) != expected_sha256:
        raise ValueError("LATENT_INTEGRITY_FAILED: staged bundle SHA-256 differs")
    return zipfile.ZipFile(bundle)


def _existing_archive(destination: Path, manifest: dict, expected_sha256: str) -> dict:
    """Accept an existing publication only when both manifest and bundle are identical."""
    existing, _ = read_archive(manifest["archive_id"], manifest["sha256"])
    bundle = destination / "archive.zip"
    if (
        existing != manifest
        or bundle.is_symlink()
        or file_sha256(bundle) != expected_sha256
    ):
        raise ValueError("LATENT_ARCHIVE_CONFLICT: preserve the existing archive")
    return existing


def restore_bundle(path: Path, expected_sha256: str) -> dict:
    """Restore fixed ZIP members atomically, retaining identity and rejecting conflicts."""
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 65 * 1024**2
        or file_sha256(path) != expected_sha256
    ):
        raise ValueError("LATENT_INTEGRITY_FAILED: supply the verified bundle SHA-256")
    root = archive_root()
    with (
        tempfile.TemporaryDirectory(prefix=".restore-", dir=root) as temporary,
        _verified_bundle(path, expected_sha256, Path(temporary)) as source,
    ):
        if sorted(source.namelist()) != ["latents.safetensors", "manifest.json"]:
            raise ValueError("LATENT_ARCHIVE_INVALID: unexpected archive members")
        for item in source.infolist():
            limit = 65536 if item.filename == "manifest.json" else MAX_TENSOR_BYTES
            if item.file_size > limit:
                raise ValueError("LATENT_ARCHIVE_INVALID: member exceeds its budget")
        manifest = json.loads(source.read("manifest.json"))
        archive_id = manifest.get("archive_id", "") if isinstance(manifest, dict) else ""
        if not isinstance(archive_id, str) or not re.fullmatch(r"latent_[0-9a-f]{32}", archive_id):
            raise ValueError("LATENT_ID_INVALID: invalid archive identity")
        validate_manifest(manifest, archive_id)
        destination = root / archive_id
        if destination.exists() or destination.is_symlink():
            return _existing_archive(destination, manifest, expected_sha256)
        staging = Path(temporary)
        for name in ("manifest.json", "latents.safetensors"):
            with source.open(name) as original, (staging / name).open("xb") as target:
                shutil.copyfileobj(original, target, 65536)
        tensor_path = staging / "latents.safetensors"
        if (
            tensor_path.stat().st_size != manifest["size_bytes"]
            or file_sha256(tensor_path) != manifest["sha256"]
        ):
            raise ValueError("LATENT_INTEGRITY_FAILED: tensor identity differs")
        load_latents(manifest, tensor_path)
        for item in staging.iterdir():
            os.chmod(item, 0o600)
            with item.open("rb") as stream:
                os.fsync(stream.fileno())
        fd = os.open(staging, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.rename(staging, destination)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return _existing_archive(destination, manifest, expected_sha256)
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return manifest


def main() -> None:
    """Restore a bundle into the explicitly configured durable runtime root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(restore_bundle(args.bundle, args.sha256), indent=2))


if __name__ == "__main__":
    main()
