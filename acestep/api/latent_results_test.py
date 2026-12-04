"""Latent association survives sequential batches and both result serialization paths."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from acestep.api.http.query_result_service import _build_store_result_payload
from acestep.api.job_generation_runtime import (
    run_generation_with_optional_sequential_cover_mode,
)
from acestep.api.jobs.local_cache_updates import update_local_cache


class LatentResultsTests(unittest.TestCase):
    """Audio index and latent index must refer to the same generated performance."""

    def test_cached_and_store_results_preserve_per_output_archives(self):
        """The cache and restart observation paths preserve the same tensor identities."""
        manifests = [{"archive_id": "first"}, {"archive_id": "second"}]
        result = {
            "audio_paths": ["first.wav", "second.wav"],
            "latent_archives": manifests,
            "dit_model": "fixture",
            "metas": {},
            "latent_decode": {"same_latents": True},
        }
        record = SimpleNamespace(
            result=result, status="succeeded", created_at=1, progress_text="done"
        )
        saved = {}
        cache = SimpleNamespace(set=lambda key, value, **kw: saved.update({key: value}))
        update_local_cache(
            cache,
            SimpleNamespace(get=lambda _: record),
            "job",
            result,
            "succeeded",
            lambda _: 1,
            "cache-",
            30,
        )
        store_result = _build_store_result_payload("job", record, lambda _: 1, str)
        for outputs in (saved["cache-job"], json.loads(store_result["result"])):
            self.assertEqual([o["latent_archive"] for o in outputs], manifests)
            self.assertTrue(all(o["dit_model"] == "fixture" for o in outputs))
            self.assertTrue(all(o["latent_decode"]["same_latents"] for o in outputs))

    def test_sequential_cover_batch_keeps_audio_and_archive_order(self):
        """A later MPS slice cannot overwrite or reuse the first slice's archive."""
        results = [
            SimpleNamespace(success=True, audios=[name], extra_outputs={})
            for name in ("first", "second")
        ]
        with patch(
            "acestep.api.latent_capture.capture_latents", side_effect=[[{"id": 1}], [{"id": 2}]]
        ) as capture:
            aggregate = run_generation_with_optional_sequential_cover_mode(
                req=SimpleNamespace(task_type="cover", retain_latents=True),
                job_id="job",
                handler_device="mps",
                config=SimpleNamespace(batch_size=2),
                params=None,
                dit_handler=None,
                llm_handler=None,
                temp_audio_dir="/unused",
                generate_music_fn=lambda **kw: results.pop(0),
                progress_cb=lambda *a, **k: None,
                log_fn=lambda _: None,
            )
        self.assertEqual(aggregate.audios, ["first", "second"])
        self.assertEqual(aggregate.extra_outputs["latent_archives"], [{"id": 1}, {"id": 2}])
        self.assertEqual(capture.call_count, 2)


if __name__ == "__main__":
    unittest.main()
