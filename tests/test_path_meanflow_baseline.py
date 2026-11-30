import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from baselines.path_meanflow import plan_path_meanflow


class _CanonicalModel:
    coordinate_scale = 12.0
    num_edges = 22

    def __init__(self):
        self.map_shape = None

    def sample(self, map_input, start, goal, **kwargs):
        self.map_shape = tuple(map_input.shape)
        return torch.zeros(1, self.num_edges, 2, device=map_input.device)

    def evaluate_trajectory_state(self, state, start, goal):
        count = 200
        weight = torch.linspace(0.0, 1.0, count, device=start.device)
        position = (
            start[:, None, :2] * (1.0 - weight[None, :, None])
            + goal[:, None, :2] * weight[None, :, None]
        ) * self.coordinate_scale
        start_yaw = torch.atan2(start[:, 3], start[:, 2])
        goal_yaw = torch.atan2(goal[:, 3], goal[:, 2])
        yaw = (
            start_yaw[:, None] * (1.0 - weight[None, :])
            + goal_yaw[:, None] * weight[None, :]
        )
        return {
            "position": position,
            "yaw": yaw,
            "curvature": torch.zeros(1, count, device=start.device),
        }


class PathMeanFlowBaselineTests(unittest.TestCase):
    def test_canonical_checkpoint_uses_padded_map_and_returns_physical_path(self):
        model = _CanonicalModel()
        checkpoint = {
            "stage": "stage2_direct_privileged_cost",
            "canonicalization_semantics": "task_midpoint_frame_padded_raster_v3",
        }
        task = SimpleNamespace(
            normals=np.dstack(
                [
                    np.ones((100, 100), dtype=np.float32),
                    np.zeros((100, 100), dtype=np.float32),
                    np.ones((100, 100), dtype=np.float32),
                ]
            ),
            mask=np.ones((100, 100), dtype=np.float32),
            start=np.array([-3.0, -2.0, 0.4], dtype=np.float32),
            goal=np.array([4.0, 5.0, -0.2], dtype=np.float32),
            path_id=7,
        )

        with patch(
            "baselines.path_meanflow.load_path_meanflow",
            return_value=(model, checkpoint, torch.device("cpu")),
        ):
            result = plan_path_meanflow(
                task, checkpoint="unused.pth", source_seed=20260817, device="cpu"
            )

        self.assertEqual(model.map_shape, (1, 4, 120, 120))
        np.testing.assert_allclose(result["path"][0], task.start, atol=2e-6)
        np.testing.assert_allclose(result["path"][-1], task.goal, atol=2e-6)
        self.assertEqual(
            result["canonicalization_semantics"],
            "task_midpoint_frame_padded_raster_v3",
        )


if __name__ == "__main__":
    unittest.main()
