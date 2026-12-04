"""Authenticated discovery and portable export of retained latent archives."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import zipfile
from pathlib import Path

from fastapi import Depends, HTTPException
from fastapi.responses import FileResponse

from acestep.latent_archive import (
    ARCHIVE_SCHEMA,
    MAX_TENSOR_BYTES,
    archive_root,
    file_sha256,
    read_archive,
)


def export_info(archive_id: str) -> dict:
    """Verify both ZIP members against the committed tensor/manifest before export."""
    manifest, tensor = read_archive(archive_id)
    bundle = tensor.parent / "archive.zip"
    if bundle.is_symlink() or bundle.stat().st_size > 65 * 1024 * 1024:
        raise ValueError("LATENT_INTEGRITY_FAILED: invalid portable archive")
    with zipfile.ZipFile(bundle) as archive:
        if sorted(archive.namelist()) != ["latents.safetensors", "manifest.json"]:
            raise ValueError("LATENT_INTEGRITY_FAILED: unexpected archive members")
        for entry in archive.infolist():
            limit = 65536 if entry.filename == "manifest.json" else MAX_TENSOR_BYTES
            if entry.file_size > limit:
                raise ValueError("LATENT_INTEGRITY_FAILED: archive member exceeds budget")
        if json.loads(archive.read("manifest.json")) != manifest:
            raise ValueError("LATENT_INTEGRITY_FAILED: bundle manifest differs")
        with archive.open("latents.safetensors") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != manifest["sha256"]:
            raise ValueError("LATENT_INTEGRITY_FAILED: bundle tensor differs")
    return {
        "manifest": manifest,
        "bundle_sha256": file_sha256(bundle),
        "bundle_size_bytes": bundle.stat().st_size,
        "download_path": f"/v1/latent_archives/{archive_id}/bundle",
    }


def register_latent_routes(app, verify_api_key, wrap_response) -> None:
    """Expose read-only archive discovery/export; decode uses the existing job queue."""

    @app.get("/v1/latent_archives", dependencies=[Depends(verify_api_key)])
    async def capabilities():
        """Report whether this deployment opts into durable latent capture."""
        enabled = bool(os.environ.get("ACESTEP_LATENT_ARCHIVE_DIR"))
        if enabled:
            await asyncio.to_thread(archive_root)
        return wrap_response(
            {
                "schema": ARCHIVE_SCHEMA,
                "enabled": enabled,
                "capture_control": "retain_latents",
                "decode_task_type": "decode_latents" if enabled else None,
                "decode_modes": ["tiled", "full"] if enabled else [],
                "decode_precisions": ["native", "float32"] if enabled else [],
            }
        )

    @app.get("/v1/latent_archives/{archive_id}", dependencies=[Depends(verify_api_key)])
    async def inspect_archive(archive_id: str):
        """Return verified archive identity without loading model weights."""
        try:
            return wrap_response(await asyncio.to_thread(export_info, archive_id))
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            raise HTTPException(400, detail=str(exc)) from exc

    @app.get("/v1/latent_archives/{archive_id}/bundle", dependencies=[Depends(verify_api_key)])
    async def download_archive(archive_id: str):
        """Download a portable ZIP containing JSON metadata and safetensors."""
        try:
            await asyncio.to_thread(export_info, archive_id)
            path = Path(archive_root()) / archive_id / "archive.zip"
            return FileResponse(path, media_type="application/zip", filename=archive_id + ".zip")
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            raise HTTPException(400, detail=str(exc)) from exc
