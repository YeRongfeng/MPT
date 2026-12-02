import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from geometry.scout import support_margin
from geometry.scout_cost import ScoutPhysicalWorld, densify_poses, scout_endpoint_cost
from geometry.scout_training import evaluate_scout_controls
from boundary_constrained_path import FirstOrderBoundaryConstrainedBSpline
from map_config import CANONICAL_MAP_CONFIG
from grad_optimizer import build_signed_mask_distance_map
from posterior_pipeline import (
    _direct_cost_mgda_update, _direct_cost_forward, _save_direct_cost_checkpoint, load_model,
)
from dit.Models import PathMeanFlowTransformer
from train_flow import build_parser
from geometry.scout_cost import scout_cost_contract
from geometry.scout_training import scout_mask_radius_meters
from mgda_utils import solve_mgda_active_set
from tests.test_scout_generation import flat_grid, ground_cloud


class ScoutCostTests(unittest.TestCase):
    def model(self):
        args = {'n_layers': 1, 'n_heads': 4, 'd_model': 64, 'd_inner': 128, 'dropout': 0.,
                'map_channels': 4, 'use_radial_output': False, 'coordinate_scale': 12.}
        return PathMeanFlowTransformer(**args).eval(), args

    def world(self, extra=None, slope=0.):
        grid = flat_grid()
        cloud = ground_cloud()
        if slope:
            angle = np.deg2rad(slope)
            grid['normal_x'][:] = np.sin(angle)
            grid['normal_z'][:] = np.cos(angle)
            xs = np.linspace(-2.95, 2.95, 60)
            grid['elevation'] = np.broadcast_to(-np.tan(angle)*xs, (60, 60)).copy()
            cloud[:, 2] = -np.tan(angle)*cloud[:, 0]
        if extra is not None:
            cloud = np.vstack([cloud, extra])
        return ScoutPhysicalWorld(grid, cloud)

    def test_ground_contact_not_collision_and_canopy_not_flattened(self):
        xy, yaw = torch.zeros(1, 2, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)
        for extra in (None, [[0., 0., 3.]]):
            features = self.world(extra).features(xy, yaw)
            self.assertTrue(bool(features['collision_ok'].all()))
            self.assertEqual(float(features['collision_penalty'].max()), 0.)
            self.assertTrue(bool(features['coverage_ok'].all()))

    def test_raised_wheel_contact_is_not_exempted(self):
        world = self.world([[.249, .29153, .1]])
        features = world.features(torch.zeros(1, 2), torch.zeros(1))
        self.assertFalse(bool(features['collision_ok'][0]))
        self.assertIn('point_collision', world.audit.audit_poses([[0., 0., 0.]])['reason'])

    def test_body_collision_has_xy_gradient_and_matches_finite_difference(self):
        world = self.world([[.12, .08, .25]])
        xy = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
        yaw = torch.zeros(1, dtype=torch.float64)
        features = world.features(xy, yaw)
        self.assertFalse(bool(features['collision_ok'][0]))
        gradient = torch.autograd.grad(features['collision_penalty'].sum(), xy)[0]
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.norm()), 0.)
        eps = 1e-5
        plus = world.features(torch.tensor([[eps, 0.]], dtype=torch.float64), yaw)['collision_penalty']
        minus = world.features(torch.tensor([[-eps, 0.]], dtype=torch.float64), yaw)['collision_penalty']
        self.assertAlmostEqual(float(gradient[0, 0]), float((plus-minus)/(2*eps)), places=5)

    def test_support_and_collision_match_independent_numpy_audit(self):
        for slope in (0., 25., 40., 55.):
            world = self.world(slope=slope)
            poses = np.array([[0., 0., yaw] for yaw in (-1., -.2, .7)])
            features = world.features(torch.tensor(poses[:, :2]), torch.tensor(poses[:, 2]))
            normal = world.audit.normals[30, 30]
            np.testing.assert_allclose(features['support_margin'].numpy(), support_margin(normal, poses[:, 2]), atol=1e-7)
            for index, pose in enumerate(poses):
                frame_normal = np.array([world.audit.sample(world.audit.normals[..., i], pose[None, :2])[0] for i in range(3)])
                z = world.audit.sample(world.audit.elevation, pose[None, :2])[0]
                reason = world.audit._body_at_pose(pose, frame_normal, z)
                self.assertEqual(bool(features['collision_ok'][index]), reason is None or not reason.startswith('point_collision'))

    def test_slope_cap_is_not_substituted_by_support_rectangle(self):
        features = self.world(slope=40.).features(torch.zeros(1, 2), torch.zeros(1))
        self.assertGreater(float(features['support_margin'][0]), 0.)
        self.assertGreater(float(features['slope_deg'][0]), 39.)

    def test_violating_support_has_finite_yaw_gradient(self):
        yaw = torch.tensor([.2], dtype=torch.float64, requires_grad=True)
        features = self.world(slope=55.).features(torch.zeros(1, 2, dtype=torch.float64), yaw)
        loss = torch.relu(-features['support_margin']).sum()
        self.assertGreater(float(loss), 0.)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(yaw.grad).all()))
        self.assertGreater(float(yaw.grad.abs().sum()), 0.)

    def test_unknown_and_outside_body_coverage_match_reference(self):
        grid = flat_grid()
        grid['observed_mask'][26:35, 26:35] = False
        world = ScoutPhysicalWorld(grid, ground_cloud())
        for pose in ([0., 0., .3], [2.9, 0., 0.]):
            result = world.features(torch.tensor([pose[:2]], dtype=torch.float64), torch.tensor([pose[2]], dtype=torch.float64))
            self.assertFalse(bool(result['coverage_ok'][0]))
            self.assertIn(world.audit.audit_poses([pose])['reason'], ('body_unknown_coverage', 'body_outside_map'))

    def test_spatial_and_yaw_densification_keeps_gradients(self):
        xy = torch.tensor([[0., 0.], [1., 0.]], requires_grad=True)
        angle = torch.tensor([0., 1.], requires_grad=True)
        dense, yaw = densify_poses(xy, angle)
        self.assertLessEqual(float(torch.linalg.vector_norm(dense[1:]-dense[:-1], dim=-1).max()), .05+1e-6)
        self.assertLessEqual(float((yaw[1:]-yaw[:-1]).abs().max()), np.deg2rad(2)+1e-6)
        (dense.sum()+yaw.sum()).backward()
        self.assertTrue(bool(torch.isfinite(xy.grad).all()))

    def test_endpoint_cost_reports_separate_collision_support_and_curvature(self):
        rep = FirstOrderBoundaryConstrainedBSpline()
        start, goal = torch.tensor([[-1., 0., 0.]]), torch.tensor([[1., 0., 0.]])
        state = torch.zeros(1, 22, 2, requires_grad=True)
        physical = evaluate_scout_controls(rep.decode_control_points(state, start, goal))
        mask = torch.ones(1, *CANONICAL_MAP_CONFIG.map_shape)
        distance = build_signed_mask_distance_map(mask, CANONICAL_MAP_CONFIG.cost_map_info())
        components, validity = scout_endpoint_cost(physical, physical, [self.world([[.12, .08, .25]])],
                                                  mask, distance, start, goal)
        self.assertFalse(bool(validity['collision_ok'][0]))
        self.assertFalse(bool(validity['strict_valid'][0]))
        self.assertTrue(bool(validity['stability_ok'][0]))
        components['task_cost'].sum().backward()
        self.assertTrue(bool(torch.isfinite(state.grad).all()))

    def test_mgda_satisfied_objectives_do_not_zero_a_violating_gradient(self):
        model = torch.nn.Linear(1, 1, bias=False)
        value = model(torch.ones(1, 1)).flatten()
        components = {'forbidden_region': value*0., 'stability': value*0., 'curvature': (value-3.).square()}
        details = _direct_cost_mgda_update(model, {'components': components, 'scout_active_violation_mgda': True}, 'cpu')
        self.assertEqual(details['alpha_K'], 1.)
        self.assertEqual(details['alpha_F'], 0.)
        self.assertGreater(float(model.weight.grad.norm()), 0.)
        solution = solve_mgda_active_set(torch.eye(3), active_objectives=[])
        self.assertEqual(float(solution['alpha'].sum()), 0.)

    def test_all_satisfied_mgda_is_a_finite_noop(self):
        model = torch.nn.Linear(1, 1, bias=False)
        zero = model(torch.ones(1, 1)).flatten()*0.
        output = {'components': {key: zero for key in ('forbidden_region', 'stability', 'curvature')},
                  'scout_active_violation_mgda': True}
        details = _direct_cost_mgda_update(model, output, 'cpu')
        self.assertEqual(details['mgda_norm'], 0.)
        self.assertEqual(details['mgda_ratio'], 0.)
        self.assertEqual(details['mgda_responsive_objective_count'], 0)

    def test_context_worlds_are_aligned_with_repeated_sources(self):
        model, _ = self.model()
        maps = torch.zeros(2, 4, 120, 120)
        maps[:, 2:] = 1.
        start, goal = torch.tensor([[-1., 0., 0.]]).repeat(2, 1), torch.tensor([[1., 0., 0.]]).repeat(2, 1)
        batch = {'map': maps, 'mask': torch.ones(2, 120, 120), 'start_pose': start, 'goal_pose': goal,
                 'scout_env_path': ['flat', 'obstacle']}
        worlds = {'flat': self.world(), 'obstacle': self.world([[.12, .08, .25]])}
        with patch('geometry.scout_cost.load_scout_world', side_effect=lambda key: worlds[key]):
            output = _direct_cost_forward(model, batch, 'cpu', sources_per_context=2, source=torch.zeros(4, 22, 2))
        self.assertEqual(output['scout_validity']['collision_ok'].tolist(), [True, True, False, False])
        self.assertEqual(output['condition_ids'].tolist(), [0, 0, 1, 1])

    def test_scout_stage2_checkpoint_roundtrip_without_optimizer_steps(self):
        model, model_args = self.model()
        args = build_parser().parse_args(['--data_protocol', 'scout', '--workflow', 'stage2', '--fileDir', 'unused'])
        args.vehicle_radius_meters = scout_mask_radius_meters()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'checkpoint.pth'
            _save_direct_cost_checkpoint(
                path, model, model_args, optimizer, args, epoch=-1, global_update=0,
                validation_metrics={}, best_validation_key=(0., 0., 0.), train_metrics={},
                source_generator=torch.Generator(), data_generator=torch.Generator(),
                source_checkpoint='synthetic_unit_test', stage1_environment_split=None,
                environment_split={}, validation_indices=[], baseline_validation_metrics={},
                baseline_snapshot={}, include_optimizer_state=True)
            restored, _, checkpoint = load_model(path, 'cpu', data_protocol='scout')
            self.assertEqual(checkpoint['stage2_global_update'], 0)
            self.assertEqual(checkpoint['privileged_cost_contract'], scout_cost_contract())
            self.assertTrue(all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items()))
            with self.assertRaisesRegex(ValueError, 'protocol'):
                load_model(path, 'cpu')


if __name__ == '__main__':
    unittest.main()
