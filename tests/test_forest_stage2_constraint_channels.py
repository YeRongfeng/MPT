"""Separate the forest Stage 2 XY mask cost from the normal-derived SE(2) cost."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from dataLoader_dit import compute_world_map_yaw_bins, generate_sdf_from_yaw_stability
from dit.Models import PathMeanFlowTransformer
from geometry.canonicalization import canonicalize_map
from grad_optimizer import endpoint_stability_feasibility, privileged_cost_contract, trajectory_validity_metrics
from map_config import CANONICAL_MAP_CONFIG, MAP_CONFIG, SAFETY_COST_CONFIG
from path_inputs import build_masked_normal_input, forest_checkpoint_normals
from posterior_pipeline import _direct_cost_forward


def controlled_straight_paths():
    """Hold one native curve fixed while changing the center mask or physical slope."""
    # A displaced, rotated task makes an accidental world/task frame substitution visible.
    heading = np.radians(40.)
    axis = np.array([np.cos(heading), np.sin(heading)])
    center = np.array([4., 2.])
    start = torch.tensor([*(center - 2. * axis), heading], dtype=torch.float32)
    goal = torch.tensor([*(center + 2. * axis), heading], dtype=torch.float32)
    cells = (np.arange(MAP_CONFIG.grid_size) + .5) * MAP_CONFIG.resolution - MAP_CONFIG.half_extent
    x, y = np.meshgrid(cells, cells)
    along_chord = (x - center[0]) * axis[0] + (y - center[1]) * axis[1]
    # Normals of a one-dimensional ramp, flat outside the middle of the path.
    ramp = np.tan(np.radians(35.)) * np.clip((1.6 - np.abs(along_chord)) / .4, 0., 1.)
    maps, masks, fields = [], [], []
    for slope in (0. * ramp, ramp):
        normals = np.stack([slope * axis[0], slope * axis[1], np.ones_like(slope)], axis=-1)
        normals = (normals / np.linalg.norm(normals, axis=-1, keepdims=True)).astype(np.float32)
        safe = compute_world_map_yaw_bins(*np.moveaxis(normals, -1, 0), yaw_bins=MAP_CONFIG.yaw_bins)
        field = generate_sdf_from_yaw_stability(safe, voxel_size_xy=MAP_CONFIG.resolution,
                                                 yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight)
        native = torch.from_numpy(forest_checkpoint_normals(normals)).permute(2, 0, 1)
        raster = canonicalize_map(native, start, goal, source_bounds=MAP_CONFIG.bounds,
                                  output_bounds=CANONICAL_MAP_CONFIG.bounds,
                                  output_size=CANONICAL_MAP_CONFIG.map_shape, normal_channels=(0, 1, 2))
        for blocked in (False, True):
            mask = (raster.valid_mask[0].numpy() > .999).astype(np.float32)
            if blocked:
                mid = mask.shape[0] // 2
                mask[mid - 4:mid + 2, mid - 4:mid + 4] = 0
            image = build_masked_normal_input(raster.values.permute(1, 2, 0).numpy(), mask, seed=20260831)
            maps.append(torch.from_numpy(image).permute(2, 0, 1))
            masks.append(torch.from_numpy(mask))
            fields.append(field)
    batch = dict(map=torch.stack(maps), mask=torch.stack(masks), cost_map=torch.stack(fields),
                 physical_start_pose=start.repeat(4, 1), physical_goal_pose=goal.repeat(4, 1),
                 start_pose=torch.tensor([[-2., 0., 0.]]).repeat(4, 1),
                 goal_pose=torch.tensor([[2., 0., 0.]]).repeat(4, 1))
    model = PathMeanFlowTransformer(n_layers=1, n_heads=4, d_model=64, d_inner=128,
                                    dropout=0., coordinate_scale=CANONICAL_MAP_CONFIG.half_extent).eval()
    # Only the proposed 44-D state is fixed. Decode, frame transforms, losses and
    # gradients run through the real direct-endpoint forest training entry.
    fixed_state = torch.zeros(4, model.num_edges, 2, requires_grad=True)
    with patch.object(model, 'forward', return_value=fixed_state):
        out = _direct_cost_forward(model, batch, 'cpu', sources_per_context=1, source=fixed_state.detach())
    world = out['physical_geometry']
    hard = trajectory_validity_metrics(
        world['position'], out['cost_map'], MAP_CONFIG.cost_map_info(),
        analytic_yaw=world['yaw'], analytic_curvature=world['curvature'],
        analytic_curvature_audit=out['curvature_audit'], mask=out['mask'],
        signed_mask_distance_map=out['signed_mask_distance'], mask_trajectory=out['geometry']['position'],
        mask_map_info=CANONICAL_MAP_CONFIG.cost_map_info(), start_pose=out['physical_start_pose'],
        goal_pose=out['physical_goal_pose'])
    costs = out['components']
    grads = {}
    for label in ('forbidden_region', 'stability'):
        grad, = torch.autograd.grad(costs[label].sum(), fixed_state, retain_graph=label=='forbidden_region')
        grads[label] = grad.detach()
    return costs, hard, grads


class ForestStage2ChannelTests(unittest.TestCase):
    def test_costs_and_gradients_follow_their_own_field(self):
        costs, hard, grads = controlled_straight_paths()
        self.assertEqual(hard['forbidden_region_ok'].tolist(), [True, False, True, False])
        self.assertEqual(hard['stability_ok'].tolist(), [True, True, False, False])
        self.assertEqual(hard['curvature_ok'].tolist(), [True] * 4)
        self.assertGreater(float(costs['forbidden_region'][1]), float(costs['forbidden_region'][0]))
        self.assertGreater(float(costs['stability'][2]), float(costs['stability'][0]))
        for key, first, second, active in [('forbidden_region', [0, 1], [2, 3], 1),
                                            ('stability', [0, 2], [1, 3], 2)]:
            torch.testing.assert_close(costs[key][first], costs[key][second], rtol=0, atol=0)
            torch.testing.assert_close(grads[key][first], grads[key][second], rtol=0, atol=0)
            self.assertGreater(float(grads[key][active].norm()), 0.)

    def test_hard_endpoint_and_whole_path_have_the_same_default_threshold(self):
        field = torch.ones(10, 10, 8)
        grid = dict(origin=(-1., -1., -np.pi), resolution=.2, size=(10, 10, 8))
        xy = torch.tensor([[[-.5, .1], [-.3, .1], [-.1, .1], [.1, .1]]])
        zeros = torch.zeros(1, 4)
        endpoints = torch.cat([xy[:, [0, -1]], zeros[:, :2, None]], dim=-1)
        for margin, expected in [(-.1, False), (0., False), (.1, True), (.15, True)]:
            field.fill_(margin)
            start, goal = endpoints[0]
            pre = endpoint_stability_feasibility(start, goal, field, grid)
            valid = trajectory_validity_metrics(xy, field, grid, analytic_yaw=zeros,
                                                analytic_curvature=zeros, start_pose=start, goal_pose=goal)
            self.assertEqual(pre['feasible'], expected)
            self.assertEqual(bool(valid['stability_ok'][0]), expected)
        recorded = privileged_cost_contract()['stability']
        self.assertEqual(recorded['soft_target_margin'], .15)
        self.assertEqual(recorded['hard'], 'min_stability_margin > 0.0')
        field.fill_(.15)
        self.assertFalse(endpoint_stability_feasibility(start, goal, field, grid, d_safe=.15)['feasible'])


if __name__ == '__main__':
    unittest.main()
