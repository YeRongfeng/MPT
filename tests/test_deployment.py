import json
import os
import subprocess
import sys
import tarfile
from types import SimpleNamespace
import unittest

import numpy as np
import pytest
import torch

from path_meanflow.geometry.boundary_path import PATH_REPRESENTATION_SEMANTIC_VERSION
from deployment.export_bundle import export
from deployment.inference import CANONICALIZATION_SEMANTICS, PathMeanFlowPlanner, generate_path
from path_meanflow.inference.visible_gate import _support_margin
from path_meanflow.models.transformer import PathMeanFlowTransformer
from path_meanflow.config import SAFETY_COST_CONFIG
from deployment.maps import TerrainMap, terrain_from_grid_map
from path_meanflow.perception.raster_inputs import build_masked_normal_input


def flat_map(center=(0, 0)):
    axis = -10 + (np.arange(100) + 0.5) * 0.2
    zeros = np.zeros((100, 100), dtype=np.float32)
    return TerrainMap({"elevation": zeros, "normal_x": zeros, "normal_y": zeros,
                       "normal_z": zeros + 1, "obstacle_mask": zeros},
                      axis + center[0], axis + center[1], "map")


class FixedModel:
    coordinate_scale = 12.0
    num_edges = 22

    def sample_one_step(self, map_input, start, goal, **kwargs):
        self.map_input = map_input
        self.noise = kwargs["source_noise"]
        return torch.zeros((1, 22, 2))

    def evaluate_trajectory_state(self, state, start, goal):
        t = torch.linspace(0, 1, 200)
        xy = start[:, None, :2] * (1 - t[None, :, None]) + goal[:, None, :2] * t[None, :, None]
        start_yaw = torch.atan2(start[:, 3], start[:, 2])
        goal_yaw = torch.atan2(goal[:, 3], goal[:, 2])
        yaw = start_yaw[:, None] * (1 - t) + goal_yaw[:, None] * t
        return {"position": xy * 12, "yaw": yaw, "curvature": torch.zeros((1, 200))}


class DeploymentTests(unittest.TestCase):
    def test_crop_translates_world_origin(self):
        expected = flat_map().crop([0, 0])
        actual = flat_map((105, -37)).crop([105, -37])
        for lhs, rhs in zip(expected, actual):
            np.testing.assert_allclose(lhs, rhs, atol=1e-6)

    def test_missing_measurements_and_obstacles_stay_masked(self):
        terrain = flat_map()
        terrain.layers["normal_z"][50, 50] = np.nan
        terrain.layers["obstacle_mask"] = terrain.layers["obstacle_mask"].copy()
        terrain.layers["obstacle_mask"][20, 20] = 1
        normals, mask = terrain.crop([0, 0])
        self.assertTrue(np.isfinite(normals).all())
        self.assertEqual(mask[50, 50], 0)
        self.assertEqual(mask[20, 20], 0)
        self.assertEqual(mask[80, 80], 1)

    def test_outside_source_map_does_not_become_observed(self):
        normals, mask = flat_map().crop([6, 0], vehicle_radius_meters=0)
        self.assertEqual(mask[50, 99], 0)
        self.assertEqual(mask[50, 20], 1)

    def test_shared_noise_leaves_observed_normals_unchanged(self):
        normals = np.ones((4, 6, 3), dtype=np.float32)
        mask = np.ones((4, 6), dtype=np.float32)
        mask[:, 3:] = 0
        first = build_masked_normal_input(normals, mask, seed=32)
        np.testing.assert_array_equal(first, build_masked_normal_input(normals, mask, seed=32))
        np.testing.assert_array_equal(first[:, :3, :3], normals[:, :3])
        np.testing.assert_array_equal(first[..., 3], mask)

    def test_grid_map_storage_and_circular_buffer(self):
        logical = np.arange(12, dtype=np.float32).reshape(4, 3)
        start = (2, 1)
        buffer = np.roll(logical, start, axis=(0, 1))
        expected = logical[::-1, ::-1].T
        shape = expected.shape
        for storage in ("column_index", "row_index"):
            if storage == "column_index":
                dims, data = [(storage, 3), ("row_index", 4)], buffer.flatten(order="F")
            else:
                dims, data = [(storage, 4), ("column_index", 3)], buffer.flatten(order="C")
            layout = SimpleNamespace(dim=[SimpleNamespace(label=n, size=s) for n, s in dims], data_offset=0)
            layer = SimpleNamespace(layout=layout, data=data)
            message = SimpleNamespace(
                layers=["elevation", "normal_x", "normal_y", "normal_z", "obstacle_mask"],
                data=[layer] * 5, outer_start_index=start[0], inner_start_index=start[1],
                info=SimpleNamespace(resolution=0.5, length_x=2, length_y=1.5,
                    pose=SimpleNamespace(position=SimpleNamespace(x=9, y=-4),
                                         orientation=SimpleNamespace(x=0, y=0, z=0)),
                    header=SimpleNamespace(frame_id="world", stamp=SimpleNamespace(to_sec=lambda: 12))),
            )
            terrain = terrain_from_grid_map(message)
            np.testing.assert_array_equal(terrain.layers["elevation"], expected)
            self.assertEqual(terrain.layers["elevation"].shape, shape)
            self.assertEqual(terrain.frame_id, "world")
            np.testing.assert_allclose(terrain.x, [8.25, 8.75, 9.25, 9.75])

    def test_inference_preserves_physical_endpoint_poses(self):
        terrain = flat_map()
        normals, mask = terrain.crop([0, 0])
        start, goal = np.array([-3, -2, 0.4]), np.array([4, 5, -0.2])
        model = FixedModel()
        path, curvature = generate_path(model, {"canonicalization_semantics": CANONICALIZATION_SEMANTICS},
            torch.device("cpu"), normals, mask, start, goal, seed=12)
        self.assertEqual(tuple(model.map_input.shape), (1, 4, 120, 120))
        self.assertEqual(path.shape, (200, 3))
        np.testing.assert_allclose(path[0], start, atol=2e-6)
        np.testing.assert_allclose(path[-1], goal, atol=2e-6)

    def test_outside_crop_pose_is_rejected_instead_of_clamped(self):
        normals, mask = flat_map().crop([0, 0])
        with self.assertRaisesRegex(ValueError, "inside"):
            generate_path(FixedModel(), {}, torch.device("cpu"), normals, mask,
                          [20, 0, 0], [0, 0, 0], seed=3)

    def test_endpoint_in_unknown_space_is_rejected(self):
        normals, mask = flat_map().crop([0, 0])
        mask[50, 50] = 0
        with self.assertRaisesRegex(ValueError, "start lies in unknown"):
            generate_path(FixedModel(), {}, torch.device("cpu"), normals, mask,
                          [0, 0, 0], [3, 0, 0], seed=3)


@pytest.fixture(scope="module")
def small_checkpoint(tmp_path_factory):
    args = dict(d_model=64, d_inner=128, n_heads=4, n_layers=1, map_norm="group",
                coordinate_scale=12., location_conditioning=True, location_raw_map=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        model = PathMeanFlowTransformer(**args)
    path = tmp_path_factory.mktemp("deployment") / "source.pth"
    torch.save({"domain": "forest", "model_args": args, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": {"state": {}}, "stage2_global_update": 7200,
                "representation_semantic_version": PATH_REPRESENTATION_SEMANTIC_VERSION,
                "canonicalization_semantics": CANONICALIZATION_SEMANTICS}, path)
    return path


def test_planner_visible_gate_world_normals_and_hidden_bytes(small_checkpoint):
    planner = PathMeanFlowPlanner(small_checkpoint)
    center = np.array([21., -17.])
    terrain = flat_map(center)
    world_normal = np.array([.3, -.4, np.sqrt(.75)], dtype=np.float32)
    for axis, value in zip("xyz", world_normal):
        terrain.layers["normal_" + axis] = np.full((100, 100), value, np.float32)
    terrain.layers["elevation"] = terrain.layers["elevation"].copy()
    terrain.layers["elevation"][20:40, 45:70] = np.nan
    terrain.layers["obstacle_mask"] = terrain.layers["obstacle_mask"].copy()
    terrain.layers["obstacle_mask"][60:64, 48:52] = 1.
    start, goal = np.array([-3., -2., .5]), np.array([3., 2., -.2])
    normals, mask = terrain.crop(center)
    images = []
    with planner.model.map_fe_block1.register_forward_pre_hook(
            lambda module, args: images.append(args[0].clone())):
        results = []
        for hidden in (np.nan, 173.):
            normals[mask == 0] = hidden
            results.append(planner.plan(normals, mask, start, goal, num_candidates=16,
                                        return_diagnostics=True))
    (path, curvature, diag), (alternate, alternate_curvature, alternate_diag) = results
    assert path.dtype == curvature.dtype == np.float32
    assert path.shape == (200, 3) and curvature.shape == (200,)
    assert np.isfinite(path).all() and np.isfinite(curvature).all()
    np.testing.assert_allclose(path[[0, -1]], [start, goal], rtol=0, atol=2e-5)
    np.testing.assert_array_equal(path, alternate)
    np.testing.assert_array_equal(curvature, alternate_curvature)
    assert diag == alternate_diag and json.loads(json.dumps(diag, allow_nan=False)) == diag
    assert diag["num_candidates"] == 16 and 0 <= diag["selected_index"] < 16
    assert diag["gate_passed"] == (0 < diag["gate_passed_count"] <= 16)
    assert 0 <= diag["mask_violation_count"] <= 598
    assert diag["curvature_limit"] == 1.6 and diag["peak_curvature_m_inv"] >= 0

    # Inspect the actual image seen by the network after the world-to-forest
    # sign change and the non-axis-aligned task rotation.
    assert torch.equal(images[0], images[1])
    angle = np.arctan2(4., 6.)
    c, s = np.cos(angle), np.sin(angle)
    nx, ny, nz = world_normal
    expected = [-c*nx - s*ny, s*nx - c*ny, nz]
    normal = images[0][0, :3, 60, 60]
    assert images[0][0, 3, 60, 60] == 1
    np.testing.assert_allclose(normal, expected, atol=1e-6)
    # Heading along the measured horizontal normal puts the load on the
    # longitudinal support edge, where the signed margin is b - h*tan(slope).
    heading = torch.tensor(np.arctan2(ny, nx) - angle)
    expected_margin = min(SAFETY_COST_CONFIG.stability_a_meters,
                          SAFETY_COST_CONFIG.stability_b_meters
                          - SAFETY_COST_CONFIG.stability_h_meters * np.hypot(nx, ny) / nz)
    assert _support_margin(normal, heading).item() == pytest.approx(expected_margin, abs=2e-6)


def test_planner_bare_contract(small_checkpoint):
    planner = PathMeanFlowPlanner(small_checkpoint)
    inputs = (*flat_map().crop([0, 0]), [-3, -2, .4], [3, 2, -.2])
    bare = planner.plan(*inputs)
    explicit = planner.plan(*inputs, num_candidates=1)
    diagnosed = planner.plan(*inputs, num_candidates=1, return_diagnostics=True)
    assert len(bare) == len(explicit) == 2
    assert diagnosed[2] == {"num_candidates": 1, "gate_passed": None, "selected_index": 0}
    for i in range(2):
        np.testing.assert_array_equal(bare[i], explicit[i])
        np.testing.assert_array_equal(bare[i], diagnosed[i])
    with pytest.raises(ValueError, match="positive integer"):
        planner.plan(*inputs, num_candidates=0)
    planner.checkpoint.pop("canonicalization_semantics")
    with pytest.raises(ValueError, match="canonical-frame"):
        planner.plan(*inputs, num_candidates=2)


def test_export_ships_gate_and_inference_only_weights(small_checkpoint, tmp_path):
    bundle = tmp_path / "export"
    manifest = export(small_checkpoint, bundle, archive=True)
    assert manifest["visible_gate_supported"] is True
    assert (bundle / "deployment/visible_gate.py").is_file()
    weights = torch.load(bundle / "models/path_meanflow.pth", map_location="cpu", weights_only=False)
    assert weights["stage2_global_update"] == manifest["source_update"] == 7200
    assert "optimizer_state_dict" not in weights
    with tarfile.open(tmp_path / "export.tar.gz") as archive:
        archive.extractall(tmp_path / "isolated")
    destination = tmp_path / "isolated/export"
    code = """
from pathlib import Path
import numpy as np
import path_meanflow
import torch
from deployment.inference import PathMeanFlowPlanner
from deployment.terrain_updates import TerrainMapAccumulator

assert Path(path_meanflow.__file__).resolve().is_relative_to(Path.cwd())
torch.set_num_threads(1)
planner = PathMeanFlowPlanner("models/path_meanflow.pth")
normals = np.zeros((100, 100, 3), dtype=np.float32)
normals[..., 2] = 1
path, curvature = planner.plan(normals, np.ones((100, 100)), [-3, 0, 0], [3, 0, 0], num_candidates=2)
assert path.shape == (200, 3) and np.isfinite(curvature).all()
"""
    subprocess.run(
        [sys.executable, "-S", "-c",
         "import site, sys; sys.path.extend(site.getsitepackages()); " + code],
        cwd=destination, env={**os.environ, "PYTHONPATH": ""}, check=True, timeout=60,
    )


if __name__ == "__main__":
    unittest.main()
