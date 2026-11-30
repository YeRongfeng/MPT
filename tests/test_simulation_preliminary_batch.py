import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulation.preliminary_batch import (
    METHODS,
    generate_manifest,
    select_setup_valid_manifest,
    summarize_batch,
)


def _write_grid_cache(path: Path):
    coordinates = np.arange(-20.4, 20.41, 0.2, dtype=np.float32)
    shape = (coordinates.size, coordinates.size)
    payload = {
        "x": coordinates,
        "y": coordinates,
        "elevation": np.zeros(shape, dtype=np.float32),
        "normal_x": np.zeros(shape, dtype=np.float32),
        "normal_y": np.zeros(shape, dtype=np.float32),
        "normal_z": np.ones(shape, dtype=np.float32),
        "obstacle_mask": np.zeros(shape, dtype=np.float32),
        "metadata_json": np.asarray(json.dumps({"source": "test"})),
    }
    np.savez(path, **payload)


class PreliminaryBatchTest(unittest.TestCase):
    def test_setup_selection_preserves_order_and_renumbers_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = {
                "manifest_version": 1,
                "task_count": 4,
                "tasks": [
                    {"task_id": index, "start": [index, 0, 0]}
                    for index in range(4)
                ],
            }
            setup = {
                "evidence_label": "setup",
                "criteria": {"max_position_drift_m": 0.75},
                "tasks": [
                    {"candidate_task_id": 0, "valid": True},
                    {"candidate_task_id": 1, "valid": False},
                    {"candidate_task_id": 2, "valid": True},
                    {"candidate_task_id": 3, "valid": True},
                ],
            }
            candidate_path = root / "candidates.json"
            setup_path = root / "setup.json"
            candidate_path.write_text(json.dumps(candidates))
            setup_path.write_text(json.dumps(setup))
            selected = select_setup_valid_manifest(
                candidate_path, setup_path, count=2
            )
            self.assertEqual(selected["manifest_version"], 2)
            self.assertEqual(
                [task["candidate_task_id"] for task in selected["tasks"]],
                [0, 2],
            )
            self.assertEqual(
                [task["task_id"] for task in selected["tasks"]], [0, 1]
            )

    def test_manifest_is_deterministic_and_uses_distinct_valid_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            grid_cache = Path(directory) / "grid.npz"
            _write_grid_cache(grid_cache)
            first = generate_manifest(
                grid_cache,
                count=6,
                seed=17,
                min_distance_m=4.0,
                max_distance_m=8.0,
                boundary_margin_m=1.0,
            )
            second = generate_manifest(
                grid_cache,
                count=6,
                seed=17,
                min_distance_m=4.0,
                max_distance_m=8.0,
                boundary_margin_m=1.0,
            )

            self.assertEqual(first["tasks"], second["tasks"])
            endpoints = []
            nonzero_goal_offsets = 0
            for task in first["tasks"]:
                distance = np.linalg.norm(
                    np.asarray(task["goal"][:2]) - np.asarray(task["start"][:2])
                )
                self.assertLessEqual(4.0, distance)
                self.assertLessEqual(distance, 8.0)
                endpoints.extend((tuple(task["start"][:2]), tuple(task["goal"][:2])))
                nonzero_goal_offsets += (
                    abs(task["goal_yaw_offset_from_chord_rad"]) > 0.1
                )
            self.assertEqual(len(set(endpoints)), 12)
            self.assertGreater(nonzero_goal_offsets, 0)

    def test_summary_keeps_all_and_conditional_denominators_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            manifest = {
                "tasks": [{"task_id": 0}, {"task_id": 1}],
                "methods": list(METHODS),
            }
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            plans = tmp_path / "plans"
            executions = tmp_path / "executions"
            for method in METHODS:
                (plans / method).mkdir(parents=True)
                (executions / method).mkdir(parents=True)
                (plans / method / "task_000.json").write_text(
                    json.dumps(
                        {
                            "found": True,
                            "planning_wall_time_s": 2.0,
                            "planner_compute_time_s": 1.0,
                        }
                    )
                )
                (plans / method / "task_001.json").write_text(
                    json.dumps({"found": False, "failure_reason": "no_path"})
                )
                (executions / method / "task_000.json").write_text(
                    json.dumps(
                        {
                            "status": "succeeded",
                            "move_base_succeeded": True,
                            "endpoint_position_pass": True,
                            "endpoint_yaw_pass": True,
                            "wall_time_s": 4.0,
                            "endpoint_error_m": 0.1,
                            "endpoint_yaw_error_rad": 0.2,
                            "tracking_rmse_m": 0.2,
                            "actual_path_length_m": 5.0,
                            "reference_path_length_m": 4.0,
                            "max_abs_roll_rad": 0.3,
                            "max_abs_pitch_rad": 0.4,
                        }
                    )
                )

            summary = summarize_batch(
                manifest_path,
                plans_dir=plans,
                executions_dir=executions,
            )
            for row in summary["methods"]:
                self.assertEqual(row["planning_found_rate"], 0.5)
                self.assertEqual(row["execution_success_rate_all_tasks"], 0.5)
                self.assertEqual(row["execution_success_rate_given_path"], 1.0)
                self.assertEqual(row["endpoint_yaw_pass_rate_all_tasks"], 0.5)
                self.assertEqual(row["median_endpoint_yaw_error_rad"], 0.2)
                self.assertEqual(row["median_primary_planning_time_s"], 1.0)
                self.assertEqual(
                    row["median_actual_reference_length_ratio"], 1.25
                )


if __name__ == "__main__":
    unittest.main()
