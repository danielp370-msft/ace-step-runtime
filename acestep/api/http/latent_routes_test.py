"""Authenticated latent discovery/export and ordinary queue admission tests."""

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi import Header, HTTPException

from acestep.api.http.latent_routes import register_latent_routes
from acestep.latent_archive import file_sha256, save_archive


class LatentRoutesTests(unittest.TestCase):
    """No model needs to load to retain, inspect, export or enqueue an archive."""

    def setUp(self):
        """Create a private artifact root and reuse the real release-route harness."""
        from acestep.api.http.release_task_route_http_test import (
            ReleaseTaskRouteHttpTests,
        )

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": str(self.root)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = ReleaseTaskRouteHttpTests()._build_client()
        self.addCleanup(self.client.close)

        def verify(authorization: str | None = Header(None)):
            if authorization != "Bearer test-token":
                raise HTTPException(401, "Unauthorized")

        register_latent_routes(self.client.app, verify, lambda data: {"data": data})
        self.headers = {"Authorization": "Bearer test-token"}
        self.manifest = save_archive(torch.ones(1, 25, 64), {})
        self.archive_id = self.manifest["archive_id"]
        self.endpoint = "/v1/latent_archives/" + self.archive_id

    def test_authentication_discovery_and_verified_bundle(self):
        """Archive export uses the API's authenticated surface, never raw file paths."""
        self.assertEqual(self.client.get(self.endpoint).status_code, 401)
        discovery = self.client.get("/v1/latent_archives", headers=self.headers).json()["data"]
        self.assertTrue(discovery["enabled"])
        info = self.client.get(self.endpoint, headers=self.headers).json()["data"]
        self.assertEqual(info["manifest"], self.manifest)
        bundle = self.root / self.archive_id / "archive.zip"
        self.assertEqual(info["bundle_sha256"], file_sha256(bundle))
        download = self.client.get(info["download_path"], headers=self.headers)
        self.assertEqual(download.content, bundle.read_bytes())

    def test_decode_is_queued_once_and_wrong_hash_is_not_admitted(self):
        """Decode has no independent executor or sampler bypass."""
        payload = {
            "task_type": "decode_latents",
            "model": "fixture",
            "latent_archive_id": self.archive_id,
            "latent_sha256": self.manifest["sha256"],
        }
        response = self.client.post("/release_task", json=payload, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        queue = self.client.app.state.job_queue
        self.assertEqual(queue.qsize(), 1)
        self.assertEqual(queue.get_nowait()[1].task_type, "decode_latents")
        payload["latent_sha256"] = "f" * 64
        rejected = self.client.post("/release_task", json=payload, headers=self.headers)
        self.assertEqual(rejected.status_code, 400)
        self.assertEqual(queue.qsize(), 0)

    def test_tampered_bundle_is_not_exported(self):
        """A committed tensor alone cannot conceal a corrupt portable representation."""
        bundle = self.root / self.archive_id / "archive.zip"
        with zipfile.ZipFile(bundle, "a") as archive:
            archive.writestr("extra.pkl", b"never loaded")
        self.assertEqual(self.client.get(self.endpoint, headers=self.headers).status_code, 400)

    def test_disabled_runtime_rejects_capture_before_queueing(self):
        """Opt-in requests never silently become ordinary lossy-only generations."""
        with patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": ""}):
            response = self.client.post(
                "/release_task", json={"retain_latents": True}, headers=self.headers
            )
            self.assertEqual(response.status_code, 400)
            self.assertEqual(self.client.app.state.job_queue.qsize(), 0)


if __name__ == "__main__":
    unittest.main()
