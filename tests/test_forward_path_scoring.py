import unittest
from types import SimpleNamespace

import numpy as np
import torch

from baselines.common import evaluate_xy_path, infeasible_result, summarize_records
from path_meanflow.physics.auditor import trajectory_validity_metrics
from path_meanflow.config import MAP_CONFIG


class ForwardPathScoringTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.ones(MAP_CONFIG.cost_map_size, dtype=np.float32)
        self.mask = np.ones(MAP_CONFIG.map_shape, dtype=np.float32)
        self.straight = np.array([[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])

    def score(self, path, start=None, goal=None, **kwargs):
        task = SimpleNamespace(start=path[0] if start is None else start,
                               goal=path[-1] if goal is None else goal,
                               mask=self.mask, cost_map=self.flat)
        return evaluate_xy_path(path, task, **kwargs)

    def test_mirrored_raw_paths_have_the_same_absolute_curvature(self):
        for radius, expected in ((.4, False), (.8, True)):
            angles = np.linspace(0., np.pi / 2, 2000)
            results = []
            for turn in (-1, 1):
                path = np.column_stack([radius * np.sin(angles),
                                        turn * radius * (1. - np.cos(angles)),
                                        turn * angles])
                result = self.score(path)
                self.assertEqual(result["strict_valid"], expected)
                self.assertEqual(result["curvature_ok"], expected)
                self.assertTrue(result["endpoint_yaw_ok"])
                self.assertAlmostEqual(result["max_curvature"], 1. / radius, delta=.02)
                results.append(result["max_curvature"])
            self.assertAlmostEqual(*results, places=5)

    def test_both_requested_endpoint_positions_are_hard_constraints(self):
        for end, key in ((0, "start"), (-1, "goal")):
            for offset, expected in ((.20, True), (.40, False)):
                requested = self.straight[end].copy()
                requested[:2] += [0., offset]
                result = self.score(self.straight, **{key: requested})
                self.assertEqual(result["endpoint_position_ok"], expected)
                self.assertAlmostEqual(result[key + "_position_error_m"], offset, places=6)
                self.assertTrue(result["endpoint_yaw_ok"])
                for metric in ("strict_valid", "accepted", "safe_at_k"):
                    self.assertEqual(bool(result[metric]), expected)

    def test_forged_heading_at_either_endpoint_does_not_change_actual_tangent(self):
        for end, key in ((0, "start"), (-1, "goal")):
            path = self.straight.copy()
            path[end, 2] = .65
            result = self.score(path)
            self.assertFalse(result["endpoint_yaw_ok"])
            self.assertFalse(result["strict_valid"])
            self.assertAlmostEqual(result[key + "_yaw_error"], 0., places=6)
            self.assertAlmostEqual(result[key + "_tangent_yaw_error"], .65, places=6)

    def test_native_curvature_peak_is_kept_when_resampling_and_wrapped_yaw_passes(self):
        opposite = self.straight.copy()
        opposite[:, 0] *= -1
        opposite[:, 2] = -np.pi
        goal = np.r_[opposite[-1, :2], np.pi]
        self.assertTrue(self.score(opposite, goal=goal)["strict_valid"])
        result = self.score(opposite, goal=goal, curvature=[0., -2.5, 0.])
        self.assertTrue(result["endpoint_yaw_ok"])
        self.assertFalse(result["strict_valid"])
        self.assertEqual(result["max_curvature"], 2.5)

    def test_native_circle_at_limit_uses_actual_endpoint_derivatives(self):
        angles = np.linspace(0., np.pi / 2, 3)
        for turn in (-1, 1):
            path = np.column_stack([.625 * np.sin(angles),
                                    turn * .625 * (1. - np.cos(angles)),
                                    turn * angles])
            result = self.score(path, curvature=np.full(3, turn * 1.6),
                                endpoint_tangent_yaw=turn * angles[[0, -1]])
            self.assertTrue(result["endpoint_yaw_ok"])
            self.assertTrue(result["curvature_ok"])
            self.assertTrue(result["strict_valid"])

    def test_conditional_and_all_task_denominators(self):
        good = dict(found=True, **self.score(self.straight))
        bad = dict(found=False, **infeasible_result("no_path"))
        summary = summarize_records([good, bad])
        self.assertEqual(summary["found_rate"], .5)
        self.assertEqual(summary["pass_given_found"]["strict_valid"], 1.)
        self.assertEqual(summary["feasible_at_1"], .5)
        self.assertIsNone(summarize_records([bad])["pass_given_found"]["curvature_ok"])

    def test_no_task_pose_when_yaw_is_free_and_multiple_sources_per_pose(self):
        xy = torch.tensor([self.straight[:, :2].tolist()] * 4, dtype=torch.float32)
        geometry = dict(analytic_yaw=torch.zeros(4, 3), analytic_curvature=torch.zeros(4, 3))
        def score(**kwargs):
            return trajectory_validity_metrics(xy, self.flat, MAP_CONFIG.cost_map_info(),
                                               endpoint_yaw_is_hard_constraint=False, **geometry, **kwargs)
        self.assertTrue(score()["strict_valid"].all())
        start = [[-1., 0., 0.], [-1., .4, 0.]]
        self.assertEqual(score(start_pose=start)["strict_valid"].tolist(), [True, True, False, False])


if __name__ == "__main__":
    unittest.main()
