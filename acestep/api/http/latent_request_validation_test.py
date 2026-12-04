"""Strict latent-control validation and safe HTTP admission regressions."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.datastructures import UploadFile

from acestep.api.http import release_task_route_http_test as route_tests
from acestep.api.http.release_task_models import GenerateMusicRequest
from acestep.api.http.release_task_param_parser import RequestParser


class LatentRequestValidationTests(unittest.TestCase):
    """Exercise the real parser and Pydantic model without loading a handler."""

    def setUp(self):
        """Create an isolated HTTP harness with private upload staging."""
        temporary = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.uploads = []
        environment = patch.dict(
            os.environ, {"ACESTEP_API_WORKERS": "1", "ACESTEP_QUEUE_WORKERS": "1"}
        )
        environment.start()
        self.addCleanup(environment.stop)

        async def save_upload(upload, *, prefix):
            """Stage a small upload so cleanup is observable."""
            path = self.root / (prefix + ".wav")
            path.write_bytes(await upload.read())
            await upload.close()
            self.uploads.append(path)
            return str(path)

        self.client = route_tests.ReleaseTaskRouteHttpTests()._build_client(
            request_model_cls=GenerateMusicRequest, request_parser_cls=RequestParser,
            save_upload_to_temp=save_upload, upload_file_type=UploadFile,
        )
        self.addCleanup(self.client.close)
        self.headers = {"Authorization": "Bearer test-token"}
        self.payload = {
            "task_type": "decode_latents", "model": "fixture",
            "latent_archive_id": "latent_" + "a" * 32, "latent_sha256": "b" * 64,
        }

    def test_invalid_controls_are_not_coerced_to_defaults(self):
        """Bad booleans, nulls and non-integers identify the offending field."""
        invalid = {
            "retain_latents": ["maybe", "", None, 2, [], {}],
            "decode_chunk_size": ["oops", "", None, True, 256.0, 256.5, "256.0", 7, 4097],
            "decode_overlap": ["oops", "", None, False, 64.0, 64.5, "64.0", -1, 513],
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    response = self.client.post(
                        "/release_task", json={field: value}, headers=self.headers
                    )
                    self.assertEqual(response.status_code, 422, response.text)
                    self.assertEqual(response.json()["detail"][0]["loc"], ["body", field])
        self.assertEqual(self.client.app.state.job_queue.qsize(), 0)
        self.assertEqual(self.client.app.state.pending_ids, [])

    def test_defaults_and_decimal_form_integers_remain_supported(self):
        """Ordinary generation is unchanged; valid form controls are typed."""
        for kwargs in (
            {"json": {}},
            {"data": {"retain_latents": "false", "decode_chunk_size": "512",
                      "decode_overlap": "96"}},
        ):
            response = self.client.post("/release_task", headers=self.headers, **kwargs)
            self.assertEqual(response.status_code, 200, response.text)
            req = self.client.app.state.job_queue.get_nowait()[1]
            self.assertFalse(req.retain_latents)
            self.assertEqual(req.decode_chunk_size, 512 if "data" in kwargs else 256)
            self.assertEqual(req.decode_overlap, 96 if "data" in kwargs else 64)

    def test_invalid_decode_requests_return_actionable_errors_for_all_encodings(self):
        """Model-level validation remains a 4xx even for legacy fallback parsing."""
        for kwargs in (
            {"json": {"task_type": "decode_latents"}},
            {"data": {"task_type": "decode_latents"}},
            {"content": json.dumps({"task_type": "decode_latents"}),
             "headers": {**self.headers, "Content-Type": "text/plain"}},
            {"content": "task_type=decode_latents",
             "headers": {**self.headers, "Content-Type": "text/plain"}},
        ):
            headers = kwargs.pop("headers", self.headers)
            response = self.client.post("/release_task", headers=headers, **kwargs)
            self.assertEqual(response.status_code, 422, response.text)
            self.assertIn("latent_archive_id", response.json()["detail"][0]["msg"])

    def test_invalid_multipart_decode_cleans_both_staged_uploads(self):
        """Pydantic field and model errors do not leak staged uploads."""
        for fields, message in (
            ({"task_type": "decode_latents"}, "latent_archive_id"),
            ({**self.payload, "decode_overlap": "bad"}, "valid integer"),
            ({**self.payload, "decode_chunk_size": "64"}, "twice"),
            ({**self.payload, "decode_mode": "unknown"}, "Input should be"),
        ):
            with self.subTest(fields=fields):
                response = self.client.post(
                    "/release_task", data=fields, headers=self.headers,
                    files={"ref_audio": ("ref.wav", b"ref"), "ctx_audio": ("ctx.wav", b"ctx")},
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn(message, response.json()["detail"][0]["msg"])
                self.assertTrue(self.uploads)
                self.assertFalse(any(path.exists() for path in self.uploads))
        self.assertEqual(self.client.app.state.job_queue.qsize(), 0)
        self.assertEqual(self.client.app.state.job_temp_files, {})

    def test_decode_rejects_concurrent_workers_before_archive_access(self):
        """Neither configured nor running multi-worker deployments admit decode jobs."""
        with patch("acestep.latent_archive.read_archive") as read:
            for variable in ("ACESTEP_API_WORKERS", "ACESTEP_QUEUE_WORKERS"):
                with self.subTest(variable=variable), patch.dict(os.environ, {variable: "2"}):
                    response = self.client.post(
                        "/release_task", data=self.payload, headers=self.headers,
                        files={"ref_audio": ("ref.wav", b"ref")},
                    )
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertIn(variable + "=1", response.json()["detail"])
                    self.assertFalse(any(path.exists() for path in self.uploads))
            self.client.app.state.worker_tasks = [object(), object()]
            response = self.client.post("/release_task", json=self.payload, headers=self.headers)
            self.assertEqual(response.status_code, 400, response.text)
            read.assert_not_called()
        self.assertEqual(self.client.app.state.job_queue.qsize(), 0)

    def test_single_worker_decode_and_concurrent_ordinary_generation_are_admitted(self):
        """The guard applies only to decode and preserves the default profile."""
        with (
            patch("acestep.latent_archive.archive_root", return_value=self.root),
            patch("acestep.latent_archive.read_archive") as read,
        ):
            response = self.client.post("/release_task", json=self.payload, headers=self.headers)
            self.assertEqual(response.status_code, 200, response.text)
            read.assert_called_once_with(
                self.payload["latent_archive_id"], self.payload["latent_sha256"]
            )
        with patch.dict(os.environ, {"ACESTEP_API_WORKERS": "2", "ACESTEP_QUEUE_WORKERS": "2"}):
            response = self.client.post("/release_task", json={}, headers=self.headers)
            self.assertEqual(response.status_code, 200, response.text)


if __name__ == "__main__":
    unittest.main()
