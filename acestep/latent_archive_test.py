"""Durable latent archive integrity, portability and disabled-path regressions."""

import errno
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import torch

from acestep.latent_archive import (
    archive_root,
    file_sha256,
    load_latents,
    read_archive,
    save_archive,
)
from acestep.latent_archive_restore import restore_bundle


class LatentArchiveTests(unittest.TestCase):
    """Verify that only complete, bounded non-pickle archives are published."""

    def setUp(self):
        """Create an isolated private durable root."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": str(self.root)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.tensor = torch.arange(20 * 64, dtype=torch.float32).reshape(1, 20, 64) / 1000

    def test_roundtrip_survives_reload_and_bundle_contains_exact_tensor(self):
        """A committed archive remains byte-identifiable after the writer is gone."""
        saved = save_archive(self.tensor, {"decoder": {"weights_sha256": "test"}})
        manifest, path = read_archive(saved["archive_id"], saved["sha256"])
        self.assertTrue(torch.equal(load_latents(manifest, path), self.tensor))
        with zipfile.ZipFile(path.parent / "archive.zip") as bundle:
            self.assertEqual(sorted(bundle.namelist()), ["latents.safetensors", "manifest.json"])
            self.assertEqual(json.loads(bundle.read("manifest.json")), saved)
            self.assertEqual(bundle.read("latents.safetensors"), path.read_bytes())
        self.assertFalse(any(p.name.startswith(".capture-") for p in self.root.iterdir()))

    def test_bfloat16_values_and_dtype_are_retained(self):
        """Saving does not quantize or silently convert the generated tensor."""
        tensor = self.tensor.to(torch.bfloat16)
        saved = save_archive(tensor, {})
        manifest, path = read_archive(saved["archive_id"])
        self.assertTrue(torch.equal(load_latents(manifest, path), tensor))

    def test_portable_restore_on_another_root_preserves_identity_and_is_idempotent(self):
        """Worker replacement restores the same archive, not a new generation."""
        saved = save_archive(self.tensor, {})
        bundle = self.root / saved["archive_id"] / "archive.zip"
        digest = file_sha256(bundle)
        destination = self.root / "replacement"
        with patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": str(destination)}):
            self.assertEqual(restore_bundle(bundle, digest), saved)
            self.assertEqual(restore_bundle(bundle, digest), saved)
            manifest, path = read_archive(saved["archive_id"], saved["sha256"])
            self.assertTrue(torch.equal(load_latents(manifest, path), self.tensor))
            self.assertEqual(file_sha256(path.parent / "archive.zip"), digest)
            with self.assertRaisesRegex(ValueError, "INTEGRITY"):
                restore_bundle(bundle, "f" * 64)

    def test_malformed_manifest_and_oversized_metadata_are_rejected(self):
        """Malformed JSON descriptors never reach tensor allocation."""
        saved = save_archive(self.tensor, {})
        path = self.root / saved["archive_id"] / "manifest.json"
        path.write_text("[]")
        with self.assertRaisesRegex(ValueError, "INVALID"):
            read_archive(saved["archive_id"])
        with self.assertRaisesRegex(ValueError, "64 KiB"):
            save_archive(self.tensor, {"description": "x" * 65536})

    def test_restore_rehashes_staged_bundle_before_extracting(self):
        """Source changes during copy cannot publish an unpinned portable archive."""
        saved = save_archive(self.tensor, {})
        bundle = self.root / saved["archive_id"] / "archive.zip"
        digest = file_sha256(bundle)
        destination = self.root / "replacement"
        original_copy = shutil.copyfile

        def corrupt_copy(source, target):
            """Simulate a source/copy race after the original bundle hash check."""
            result = original_copy(source, target)
            with Path(target).open("ab") as stream:
                stream.write(b"changed")
            return result

        with (
            patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": str(destination)}),
            patch("acestep.latent_archive_restore.shutil.copyfile", side_effect=corrupt_copy),
            patch("acestep.latent_archive_restore.load_latents") as load,
        ):
            with self.assertRaisesRegex(ValueError, "staged bundle SHA-256"):
                restore_bundle(bundle, digest)
            load.assert_not_called()
        self.assertEqual(list(destination.iterdir()), [])

    def test_identical_concurrent_restore_is_idempotent(self):
        """Two fully staged restores may race to publish the same archive."""
        saved = save_archive(self.tensor, {})
        bundle = self.root / saved["archive_id"] / "archive.zip"
        digest = file_sha256(bundle)
        destination = self.root / "replacement"
        barrier = Barrier(2)
        original_rename = os.rename

        def racing_rename(source, target):
            """Ensure both restorers reach the atomic publication point."""
            barrier.wait(timeout=10)
            return original_rename(source, target)

        with (
            patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": str(destination)}),
            patch("acestep.latent_archive_restore.os.rename", side_effect=racing_rename),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            futures = [executor.submit(restore_bundle, bundle, digest) for _ in range(2)]
            self.assertEqual([future.result(timeout=15) for future in futures], [saved, saved])
            self.assertEqual(read_archive(saved["archive_id"])[0], saved)
            self.assertEqual(file_sha256(destination / saved["archive_id"] / "archive.zip"), digest)
        self.assertEqual([path.name for path in destination.iterdir()], [saved["archive_id"]])

    def test_conflicting_concurrent_restore_is_not_accepted(self):
        """Losing publication cannot conceal a different winner's bundle."""
        saved = save_archive(self.tensor, {})
        bundle = self.root / saved["archive_id"] / "archive.zip"
        digest = file_sha256(bundle)
        destination = self.root / "replacement"

        def conflicting_rename(source, target):
            """Publish different bundle bytes before the losing atomic rename."""
            shutil.copytree(source, target)
            with (target / "archive.zip").open("ab") as stream:
                stream.write(b"conflict")
            raise OSError(errno.ENOTEMPTY, "another restore published first")

        with (
            patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": str(destination)}),
            patch("acestep.latent_archive_restore.os.rename", side_effect=conflicting_rename),
        ):
            with self.assertRaisesRegex(ValueError, "LATENT_ARCHIVE_CONFLICT"):
                restore_bundle(bundle, digest)
        published = destination / saved["archive_id"]
        self.assertNotEqual(file_sha256(published / "archive.zip"), digest)
        self.assertEqual(list(destination.iterdir()), [published])

    def test_corruption_and_wrong_expected_hash_fail_before_loading(self):
        """A decoder cannot silently consume changed generation latents."""
        saved = save_archive(self.tensor, {})
        with self.assertRaisesRegex(ValueError, "INTEGRITY"):
            read_archive(saved["archive_id"], "f" * 64)
        _, path = read_archive(saved["archive_id"])
        content = path.read_bytes()
        path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "INTEGRITY"):
            read_archive(saved["archive_id"])

    def test_invalid_shape_nan_and_path_are_rejected(self):
        """Malformed tensors/identifiers never become usable artifacts."""
        for tensor in (
            torch.zeros(2, 20, 64),
            torch.zeros(1, 20, 63),
            torch.full((1, 20, 64), float("nan")),
        ):
            with self.assertRaisesRegex(ValueError, "LATENT_INVALID"):
                save_archive(tensor, {})
        with self.assertRaisesRegex(ValueError, "ID_INVALID"):
            read_archive("../outside")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_disabled_profile_does_not_create_storage(self):
        """An ordinary deployment does not acquire a new persistence dependency."""
        with patch.dict(os.environ, {"ACESTEP_LATENT_ARCHIVE_DIR": ""}):
            with self.assertRaisesRegex(ValueError, "DISABLED"):
                archive_root()


if __name__ == "__main__":
    unittest.main()
