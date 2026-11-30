import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulation.screen_scout_paths import (
    audit_path,
    densify_poses,
    recover_recorded_forest_mask,
    summarize,
)


class ScoutPathScreenTest(unittest.TestCase):
    def test_rotation_only_segments_and_wrap_are_sampled(self):
        poses = densify_poses([[0, 0, np.deg2rad(179)], [0, 0, np.deg2rad(-179)]])
        self.assertGreaterEqual(len(poses), 3)
        self.assertTrue((np.abs(np.diff(poses[:, 2])) <= np.deg2rad(1) + 1e-12).all())
        self.assertAlmostEqual(poses[-1, 2]-poses[0, 2], np.deg2rad(2))

    def test_missing_obstacles_are_unassessed_not_clear(self):
        row = audit_path([[0, 0, 0]], None, np.zeros((31, 31), bool), (-1.55, -1.55), .1)
        self.assertIsNone(row["body_clear_under_xy_proxy"])
        self.assertIsNone(row["obstacle_overlap"])
        summary = summarize([row])
        self.assertEqual(summary["unassessed_missing_obstacles"], 1)
        self.assertEqual(summary["obstacle_assessed"], 0)

    def test_unknown_and_obstacle_flags_are_distinct(self):
        unknown = np.zeros((31, 31), bool)
        obstacle = np.zeros_like(unknown)
        unknown[15, 17] = True
        row = audit_path([[0, 0, 0]], obstacle, unknown, (-1.55, -1.55), .1)
        self.assertTrue(row["unknown_cell_overlap"])
        self.assertFalse(row["obstacle_overlap"])
        self.assertFalse(row["body_clear_under_xy_proxy"])

    def test_buffer_only_is_not_reported_as_body_collision(self):
        unknown = np.zeros((31, 31), bool)
        obstacle = np.zeros_like(unknown)
        obstacle[15, 21] = True  # center x=.6 m
        row = audit_path([[0, 0, 0]], obstacle, unknown, (-1.55, -1.55), .1)
        self.assertTrue(row["body_clear_under_xy_proxy"])
        self.assertFalse(row["obstacle_overlap"])
        self.assertTrue(row["body_clear_but_box_buffer_obstacle_flag"])

    def test_forest_proxy_reconstruction_matches_saved_generation_record(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)/"map_001"
            zeros, ones = np.zeros((3, 3), np.float32), np.ones((3, 3), np.float32)
            np.savez(base.with_suffix(".npz"), elevation=zeros, normal_x=zeros, normal_y=zeros, normal_z=ones)
            points = np.array([[0, 0, 3], [0, 0, 0]], dtype="<f4")
            header = ("FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                      "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n")
            base.with_suffix(".pcd").write_bytes(header.encode("ascii") + points.tobytes())
            data = {"tensor": np.stack([zeros, zeros, zeros, ones], -1),
                    "resolution": 1., "bounds": (-1.5, 1.5, -1.5, 1.5),
                    "endpoint_obstacle_filter": {"point_count": 2, "above_surface_point_count": 1,
                                                 "occupied_cell_count": 1, "height_threshold_m": 2.}}
            mask, _ = recover_recorded_forest_mask(data, base)
            self.assertEqual(int(mask.sum()), 1)
            self.assertTrue(mask[1, 1])
            data["endpoint_obstacle_filter"]["occupied_cell_count"] = 2
            with self.assertRaisesRegex(ValueError, "differs from saved generation record"):
                recover_recorded_forest_mask(data, base)


if __name__ == "__main__":
    unittest.main()
