"""Analytic path geometry, coordinate frames and point-cloud obstacle extraction."""

import math
import unittest

import numpy as np
import torch

from path_meanflow.config import MAP_CONFIG
from path_meanflow.geometry.boundary_path import BoundaryConstrainedPathRepresentation
from path_meanflow.geometry.poses import normalize_poses
from path_meanflow.geometry.pointcloud_seg import OBSTACLE_SEGMENTATION_SEMANTICS, segment_pointcloud_obstacles
from path_meanflow.models.transformer import PathMeanFlowTransformer
from path_meanflow.geometry.raster import path_pixels
from path_meanflow.physics.auditor import trajectory_validity_metrics
from path_meanflow.geometry.canonical import (
    canonicalize_map,
    canonicalize_pose,
    canonicalize_residual,
    canonicalize_trajectory,
    decanonicalize_pose,
    decanonicalize_residual,
    decanonicalize_trajectory,
    wrap_angle,
)


def _poses(dtype=torch.float64):
    start = torch.tensor([[1.25, -2.0, 2.9]], dtype=dtype)
    goal = torch.tensor([[4.25, 2.0, -2.8]], dtype=dtype)
    return start, goal


class CanonicalizationTests(unittest.TestCase):
    def test_pose_round_trip_midpoint_origin_symmetric_endpoints_and_yaw_wrap(self):
        start, goal = _poses()
        poses = torch.tensor(
            [[[-2.0, 1.0, -3.5], [4.0, -3.0, 3.8]]], dtype=torch.float64
        )
        canonical = canonicalize_trajectory(poses, start, goal)
        restored = decanonicalize_trajectory(canonical, start, goal)
        self.assertTrue(
            torch.allclose(restored[..., :2], poses[..., :2], atol=1e-10)
        )
        self.assertTrue(
            torch.allclose(
                wrap_angle(restored[..., 2]),
                wrap_angle(poses[..., 2]),
                atol=1e-10,
            )
        )

        start_c = canonicalize_pose(start, start, goal)
        goal_c = canonicalize_pose(goal, start, goal)
        endpoint_distance = torch.linalg.vector_norm(
            goal[:, :2] - start[:, :2], dim=1
        )
        self.assertTrue(
            torch.allclose(
                start_c[:, 0], -0.5 * endpoint_distance, atol=1e-10
            )
        )
        self.assertTrue(
            torch.allclose(
                goal_c[:, 0], 0.5 * endpoint_distance, atol=1e-10
            )
        )
        self.assertTrue(
            torch.allclose(
                start_c[:, 1], torch.zeros_like(start_c[:, 1]), atol=1e-10
            )
        )
        self.assertTrue(
            torch.allclose(
                goal_c[:, 1], torch.zeros_like(goal_c[:, 1]), atol=1e-10
            )
        )
        self.assertTrue(
            bool(torch.all((start_c[:, 2] >= -math.pi) & (start_c[:, 2] < math.pi)))
        )

        restored_start = decanonicalize_pose(start_c, start, goal)
        self.assertTrue(torch.allclose(restored_start, start, atol=1e-10))

    def test_map_spatial_and_normal_transform_and_scalar_elevation(self):
        raw = torch.zeros(4, 5, 5)
        raw[0, 3, 2] = 7.0
        raw[1, 3, 2] = 1.0
        raw[3] = 1.0
        start = torch.tensor([0.0, -1.0, 0.25])
        goal = torch.tensor([0.0, 1.0, -0.25])
        result = canonicalize_map(
            raw,
            start,
            goal,
            source_bounds=(-2.0, 2.0, -2.0, 2.0),
            output_bounds=(-2.0, 2.0, -2.0, 2.0),
            normal_channels=(1, 2, 3),
            mode="nearest",
        )
        self.assertEqual(float(result.values[0, 2, 3]), 7.0)
        self.assertTrue(
            torch.allclose(result.values[1, 2, 3], torch.tensor(0.0), atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(result.values[2, 2, 3], torch.tensor(-1.0), atol=1e-6)
        )
        self.assertEqual(float(result.values[3, 2, 3]), 1.0)
        self.assertEqual(float(result.valid_mask[0, 2, 3]), 1.0)

    def test_same_source_has_same_canonical_value_under_rotated_task(self):
        generator = torch.Generator().manual_seed(13)
        source_c = torch.randn(1, 25, 2, generator=generator)
        source_c = source_c - source_c.mean(dim=1, keepdim=True)
        start_1 = torch.tensor([[0.0, 0.0, 0.2]])
        goal_1 = torch.tensor([[4.0, 0.0, -0.3]])
        alpha = 1.1
        rotation_task = torch.tensor([[0.0, 0.0, alpha]])
        translation = torch.tensor([[-1.2, 2.3]])

        def rotate(xy):
            c, s = math.cos(alpha), math.sin(alpha)
            matrix = torch.tensor([[c, -s], [s, c]])
            return xy @ matrix.T

        source_global_1 = source_c
        source_global_2 = rotate(source_global_1)
        start_2 = torch.cat(
            (
                rotate(start_1[:, :2]) + translation,
                rotation_task[:, 2:3] + start_1[:, 2:3],
            ),
            dim=1,
        )
        goal_2 = torch.cat(
            (
                rotate(goal_1[:, :2]) + translation,
                rotation_task[:, 2:3] + goal_1[:, 2:3],
            ),
            dim=1,
        )
        canonical_1 = canonicalize_residual(source_global_1, start_1, goal_1)
        canonical_2 = canonicalize_residual(source_global_2, start_2, goal_2)
        self.assertTrue(torch.allclose(canonical_1, canonical_2, atol=2e-6))

    def test_support_mask_keeps_the_outer_half_cell_of_the_physical_map(self):
        raw = torch.ones(1, 100, 100)
        start = torch.tensor([-1.0, 0.0, 0.0])
        goal = torch.tensor([1.0, 0.0, 0.0])
        result = canonicalize_map(
            raw,
            start,
            goal,
            source_bounds=(-10.0, 10.0, -10.0, 10.0),
            output_bounds=(-12.0, 12.0, -12.0, 12.0),
            output_size=(120, 120),
            normal_channels=None,
        )
        # Output centers are 9.9, 10.1, and 10.3 m.  The first two cells
        # intersect the physical map; the third is pure canonical padding.
        row = 60
        self.assertEqual(float(result.valid_mask[0, row, 109]), 1.0)
        self.assertEqual(float(result.valid_mask[0, row, 110]), 1.0)
        self.assertEqual(float(result.valid_mask[0, row, 111]), 0.0)

    def test_disabled_map_path_is_bitwise_identity(self):
        map_tensor = torch.randn(3, 11, 9)
        start = torch.tensor([1.0, -2.0, 0.0])
        goal = torch.tensor([2.0, 4.0, 0.0])
        result = canonicalize_map(
            map_tensor,
            start,
            goal,
            source_bounds=(-1.0, 1.0, -1.0, 1.0),
            enabled=False,
        )
        self.assertEqual(result.values.data_ptr(), map_tensor.data_ptr())
        self.assertTrue(torch.equal(result.values, map_tensor))
        self.assertTrue(torch.equal(result.valid_mask, torch.ones(1, 11, 9)))



def _physical_poses():
    start = torch.tensor([[0.0, 0.0, 0.4], [-2.0, 1.0, -0.7]])
    goal = torch.tensor([[5.0, 3.0, -0.2], [4.0, 6.0, 0.8]])
    return start, goal


def test_production_model_uses_unconstrained_44d_state():
    model = PathMeanFlowTransformer(
        n_layers=1,
        n_heads=4,
        d_model=64,
        d_inner=128,
        dropout=0.0,
    ).eval()
    start_pose, goal_pose = _physical_poses()
    start, goal = normalize_poses(
        start_pose, goal_pose, model.coordinate_scale, torch.device("cpu")
    )
    source = torch.randn(2, 22, 2)
    output = model(
        torch.randn(2, 4, 100, 100),
        source,
        torch.ones(2),
        torch.zeros(2),
        start,
        goal,
    )
    assert output.shape == (2, 22, 2)
    assert model.validate_path_coordinates(source).data_ptr() == source.data_ptr()
    geometry = model.evaluate_trajectory_state(output, start, goal)
    start_error = torch.atan2(
        torch.sin(geometry["yaw"][:, 0] - start_pose[:, 2]),
        torch.cos(geometry["yaw"][:, 0] - start_pose[:, 2]),
    ).abs()
    goal_error = torch.atan2(
        torch.sin(geometry["yaw"][:, -1] - goal_pose[:, 2]),
        torch.cos(geometry["yaw"][:, -1] - goal_pose[:, 2]),
    ).abs()
    assert float(torch.maximum(start_error, goal_error).max()) < 5e-4


def test_hard_validity_requires_analytic_geometry():
    bridge = BoundaryConstrainedPathRepresentation()
    start_pose, goal_pose = _physical_poses()
    state = torch.randn(2, 22, 2)
    geometry = bridge.evaluate(state, start_pose, goal_pose)
    stability = torch.ones(MAP_CONFIG.cost_map_size)
    try:
        trajectory_validity_metrics(
            geometry["position"],
            stability,
            MAP_CONFIG.cost_map_info(),
            start_pose=start_pose,
            goal_pose=goal_pose,
        )
    except ValueError as error:
        assert "analytic_yaw" in str(error)
    else:
        raise AssertionError("finite-difference hard-validity was accepted")

    result = trajectory_validity_metrics(
        geometry["position"],
        stability,
        MAP_CONFIG.cost_map_info(),
        analytic_yaw=geometry["yaw"],
        analytic_curvature=geometry["curvature"],
        start_pose=start_pose,
        goal_pose=goal_pose,
    )
    assert bool(result["endpoint_yaw_ok"].all())


def test_dense_curvature_audit_controls_hard_validity():
    bridge = BoundaryConstrainedPathRepresentation()
    start_pose, goal_pose = _physical_poses()
    state = torch.zeros(2, 22, 2)
    geometry = bridge.evaluate(state, start_pose, goal_pose)
    dense_curvature = torch.zeros_like(geometry["curvature"])
    audit_curvature = torch.zeros(2, 1001)
    audit_curvature[0, 517] = 2.5
    result = trajectory_validity_metrics(
        geometry["position"],
        torch.ones(MAP_CONFIG.cost_map_size),
        MAP_CONFIG.cost_map_info(),
        analytic_yaw=geometry["yaw"],
        analytic_curvature=dense_curvature,
        analytic_curvature_audit=audit_curvature,
        start_pose=start_pose,
        goal_pose=goal_pose,
    )
    assert result["curvature_ok"].tolist() == [False, True]
    assert torch.allclose(result["dense_max_curvature"], torch.zeros(2))
    assert torch.allclose(result["max_curvature"], torch.tensor([2.5, 0.0]))
    assert result["curvature_audit_points"].tolist() == [1001, 1001]


def test_model_curvature_audit_uses_physical_units():
    model = PathMeanFlowTransformer(
        n_layers=1,
        n_heads=4,
        d_model=64,
        d_inner=128,
        dropout=0.0,
    ).eval()
    start_pose, goal_pose = _physical_poses()
    start, goal = normalize_poses(
        start_pose, goal_pose, model.coordinate_scale, torch.device("cpu")
    )
    state = torch.zeros(2, 22, 2)
    actual = model.audit_trajectory_state_curvature(state, start, goal)
    expected = model.trajectory_representation.audit_curvature(
        state,
        model._condition_pose_to_xy_yaw(start),
        model._condition_pose_to_xy_yaw(goal),
    ) / model.coordinate_scale
    assert actual.shape == (2, 1001)
    assert torch.allclose(actual, expected)


SHAPE = (100, 100)
BOUNDS = (-10., 10., -10., 10.)


def _pointcloud():
    grid = np.arange(-12.8, 13., .16)
    ground = np.column_stack((np.tile(grid, len(grid)), np.repeat(grid, len(grid)),
                              np.zeros(len(grid)**2)))
    bx, by = np.meshgrid(np.linspace(-.7, .7, 24), np.linspace(-.5, .5, 16))
    box = np.column_stack((bx.ravel() + 3, by.ravel() - 2, np.full(bx.size, .85)))
    angle = np.linspace(0, 2*np.pi, 30, endpoint=False)
    rr, th = np.meshgrid(np.linspace(0, .23, 15), angle)
    cone = np.column_stack((rr.ravel()*np.cos(th).ravel() - 3,
                            rr.ravel()*np.sin(th).ravel() + 2, .65*(1-rr.ravel()/.23)))
    rr, th = np.meshgrid(np.linspace(0, .45, 18), angle)
    rock = np.column_stack((rr.ravel()*np.cos(th).ravel() + 3,
                            rr.ravel()*np.sin(th).ravel() + 4,
                            .40 * np.sqrt(np.maximum(0, 1 - (rr.ravel()/.45)**2))))
    tree = np.array([[-5., -4., 5.], [-4.2, -4., 7.]])
    return np.concatenate((ground, box, cone, rock, tree)), (box, cone, rock, tree)


def test_pcseg_detects_box_cone_rock_and_sparse_tree():
    xyz, objects = _pointcloud()
    bottom_outlier = np.array([[0., 0., -250.]])
    result = segment_pointcloud_obstacles(np.vstack([xyz, bottom_outlier]))
    assert result["metadata"]["semantics"] == OBSTACLE_SEGMENTATION_SEMANTICS
    mask = result["obstacle_mask"]
    assert mask.shape == SHAPE and mask.dtype == np.float32
    assert result["hag"].dtype == np.float32
    assert np.array_equal(result["free_mask"], 1. - mask)
    for obj in objects:
        center = obj[np.argmax(obj[:, 2]), :2]
        assert mask[path_pixels(center[None], SHAPE, BOUNDS, .2)].all()
    assert result["is_obstacle_point"][-3:-1].all()
    assert not result["is_obstacle_point"][-1]
    assert mask.mean() < .03
