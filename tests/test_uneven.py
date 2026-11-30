"""Unit tests for the Uneven Planner baseline adapter."""

import unittest

import numpy as np

from baselines.export_elevation_pcd import elevation_to_dense_xyz, elevation_to_xyz
from baselines.uneven import _diagnostic_tail, _parse_path, _parse_timings


class UnevenAdapterTests(unittest.TestCase):
    def test_parse_path_ignores_ros_logs(self):
        stdout = """
[ INFO] map: SO(2) --> RXS2 done.
PATH -1.0 2.0 0.3
PATH 0.0 2.5 0.4
"""
        path = _parse_path(stdout)
        self.assertIsInstance(path, np.ndarray)
        self.assertEqual(path.shape, (2, 3))
        np.testing.assert_allclose(path[0], [-1.0, 2.0, 0.3])

    def test_parse_path_requires_two_points(self):
        self.assertIsNone(_parse_path("PATH 1.0 2.0 0.0\n"))

    def test_parse_internal_timings(self):
        timings = _parse_timings(
            "[uneven_plan_once] TIMING map_setup_s=1.25 "
            "planner_compute_s=0.375\n"
        )
        self.assertEqual(timings["map_setup_time_s"], 1.25)
        self.assertEqual(timings["planner_compute_time_s"], 0.375)

    def test_diagnostic_tail_is_bounded(self):
        self.assertEqual(_diagnostic_tail("a\nb\nc\n", lines=2), "b\nc")

    def test_partial_point_cloud_contains_only_observed_cells(self):
        elevation = np.arange(6, dtype=np.float32).reshape(2, 3)
        mask = np.asarray([[1, 0, 1], [0, 0, 1]], dtype=np.float32)
        points = elevation_to_xyz(elevation, mask)
        self.assertEqual(points.shape, (3, 3))
        np.testing.assert_allclose(points[:, 2], [0.0, 2.0, 5.0])

    def test_dense_point_cloud_expands_only_observed_cells(self):
        elevation = np.asarray([[1.0, 2.0]], dtype=np.float32)
        mask = np.asarray([[1.0, 0.0]], dtype=np.float32)
        points = elevation_to_dense_xyz(
            elevation,
            mask,
            point_spacing=0.1,
        )
        self.assertEqual(points.shape, (2, 3))
        np.testing.assert_allclose(points[:, 2], 1.0)


if __name__ == "__main__":
    unittest.main()
