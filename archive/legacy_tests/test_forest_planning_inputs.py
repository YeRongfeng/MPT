import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from baselines.check_route_choice_normals import (
    InputCaptured, InputProbe, SEED, known_message, training_input,
)
from baselines.common import make_task
from baselines.path_meanflow import plan_path_meanflow
from deployment.inference import CANONICALIZATION_SEMANTICS, PathMeanFlowPlanner
from deployment.maps import TerrainMap, terrain_from_grid_map
from simulation.live_planning import build_live_task, live_stability_field, load_live_crop


def save_grid(path, axis, layers):
    np.savez(path, x=axis, y=axis, metadata_json=json.dumps({"frame_id": "map"}), **layers)


class ForestPlanningInputTests(unittest.TestCase):
    def test_marking_an_obstacle_changes_mask_but_preserves_measured_slope_risk(self):
        _, axis, layers, _ = known_message()
        angle = np.deg2rad(35.)
        layers["elevation"][:] = axis[None, :] * np.tan(angle)
        for component, value in zip("xyz", [-np.sin(angle), 0., np.cos(angle)]):
            layers["normal_" + component].fill(value)
        layers["obstacle_mask"].fill(0.)
        # The camera has no slope measurement at this neighboring cell.
        layers["normal_z"][55, 40] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "world.npz"
            save_grid(path, axis, layers)
            open_map = load_live_crop(path)
            open_labels, open_field = live_stability_field(open_map)
            layers["obstacle_mask"][50, 40] = 1.
            layers["obstacle_mask"][50, 45] = np.nan
            save_grid(path, axis, layers)
            blocked_map = load_live_crop(path)
            blocked_labels, blocked_field = live_stability_field(blocked_map)
        self.assertEqual(open_map["mask"][50, 40], 1.)
        self.assertEqual(blocked_map["mask"][50, 40], 0.)
        self.assertEqual(blocked_map["mask"][50, 45], 0.)
        np.testing.assert_array_equal(open_labels, blocked_labels)
        np.testing.assert_array_equal(open_field, blocked_field)
        self.assertFalse(blocked_labels[55, 40].any())
        yaw_zero = blocked_labels.shape[-1] // 2
        yaw_fifty = yaw_zero + round(50 * blocked_labels.shape[-1] / 360)
        self.assertEqual(blocked_labels[50, 40, yaw_zero], 0.)
        self.assertEqual(blocked_labels[50, 40, yaw_fifty], 1.)

    def test_saved_forest_live_gazebo_and_ugv_inputs_match_training_after_rotation(self):
        msg, axis, layers, _ = known_message()
        yaw = np.arctan2(2., 3.)
        start, goal = np.float32([-3., -2., yaw]), np.float32([3., 2., yaw])
        ckpt = {"canonicalization_semantics": CANONICALIZATION_SEMANTICS, "data_protocol": "legacy"}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            expected = training_input(folder, layers, start, goal)
            saved_task = make_task(folder / "env000000", 0, mask_mode="full")
            grid = folder / "world.npz"
            save_grid(grid, axis, layers)
            live_task = build_live_task(grid, start=start, goal=goal)
            with patch("baselines.path_meanflow.load_path_meanflow",
                       return_value=(InputProbe(12.), ckpt, torch.device("cpu"))):
                for label, task in [("saved forest", saved_task), ("live Gazebo", live_task)]:
                    with self.subTest(source=label):
                        with self.assertRaises(InputCaptured) as result:
                            plan_path_meanflow(task, checkpoint="probe", source_seed=SEED, device="cpu")
                        np.testing.assert_array_equal(result.exception.tensor, expected)

            with patch("deployment.inference.load_inference_model", return_value=(InputProbe(12.), ckpt)):
                planner = PathMeanFlowPlanner("probe")
            for label, grid_map in [("ROS GridMap", terrain_from_grid_map(msg)), ("measured NPZ", TerrainMap.from_npz(grid))]:
                with self.subTest(source=label):
                    normals, mask = grid_map.crop((0., 0.))
                    with self.assertRaises(InputCaptured) as result:
                        planner.plan(normals, mask, start, goal, seed=SEED)
                    np.testing.assert_array_equal(result.exception.tensor, expected)

    def test_unknown_and_known_blocked_cells_have_distinct_normal_support(self):
        _, axis, layers, world = known_message()
        known_obstacle = (60, 25)
        self.assertGreater(layers["obstacle_mask"][known_obstacle], .5)
        unknown = (40, 65)
        layers["obstacle_mask"][unknown] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "world.npz"
            save_grid(path, axis, layers)
            live = load_live_crop(path)
            measured, mask = TerrainMap.from_npz(path).crop((0., 0.))
        for normals, center_mask in [(measured, mask), (live["measured_world_normals"], live["mask"])]:
            np.testing.assert_allclose(normals[known_obstacle], world, atol=1e-6)
            np.testing.assert_array_equal(normals[unknown], [0., 0., 1.])
            self.assertEqual(center_mask[known_obstacle], 0)
            row, col = unknown
            np.testing.assert_array_equal(center_mask[row, col:col + 3], [0., 0., 1.])
        # Existing planner adapters still see physical world slopes on usable
        # ground and their original upright sentinel inside an obstacle.
        np.testing.assert_array_equal(live["normals"][known_obstacle], [0., 0., 1.])
        np.testing.assert_allclose(live["normals"][25, 25], world, atol=1e-6)
