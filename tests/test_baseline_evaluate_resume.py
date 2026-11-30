import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from baselines.evaluate import (
    _evaluation_payload,
    _resume_records,
    _write_evaluation_payload,
)
from baselines.merge_evaluation_shards import merge_shards


class BaselineEvaluationResumeTests(unittest.TestCase):
    def _args(self):
        return SimpleNamespace(
            method="uneven",
            dataFolder="data/stage1_combined",
            split="val",
            mask_mode="full",
            p_mask=1.0,
            mask_seed=20260817,
            checkpoint=None,
            stability_map_root="baselines/evaluation_assets/stability_maps",
        )

    def _payload(self):
        return _evaluation_payload(
            self._args(),
            environment_selection={
                "source": "checkpoint",
                "checkpoint": "baseline.pth",
                "key": "validation",
                "count": 1,
            },
            environments=["env000001"],
            records=[
                {
                    "environment": "env000001",
                    "path_id": 0,
                    "found": False,
                }
            ],
            expected_task_count=2,
            complete=False,
        )

    def test_partial_payload_round_trips_for_resume(self):
        payload = self._payload()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            _write_evaluation_payload(output, payload)
            records = _resume_records(output, payload)
            self.assertEqual(records, payload["records"])
            self.assertFalse(output.with_suffix(".json.tmp").exists())

    def test_resume_rejects_protocol_change(self):
        payload = self._payload()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            _write_evaluation_payload(output, payload)
            changed = dict(payload)
            changed["mask_mode"] = "partial"
            with self.assertRaisesRegex(ValueError, "mask_mode"):
                _resume_records(output, changed)

    def test_resume_rejects_records_scored_by_old_rules(self):
        payload = self._payload()
        old = dict(payload)
        old.pop("scoring_protocol")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.json"
            _write_evaluation_payload(path, old)
            with self.assertRaisesRegex(ValueError, "scoring_protocol"):
                _resume_records(path, payload)

    def test_merge_shards_checks_indices_and_task_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(2):
                payload = self._payload()
                payload["task_shard_count"] = 2
                payload["task_shard_index"] = index
                payload["expected_task_count"] = 1
                payload["complete"] = True
                payload["records"] = [
                    {
                        "environment": "env000001",
                        "path_id": index,
                        "found": False,
                        "planning_time_s": 1.0,
                    }
                ]
                path = Path(directory) / f"shard_{index}.json"
                _write_evaluation_payload(path, payload)
                paths.append(path)
            merged = merge_shards(paths)
            self.assertTrue(merged["complete"])
            self.assertEqual(merged["expected_task_count"], 2)
            self.assertEqual(len(merged["records"]), 2)


if __name__ == "__main__":
    unittest.main()
