import copy
from dataclasses import asdict
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from boundary_constrained_path import FirstOrderBoundaryConstrainedBSpline
from dataLoader_dit import UnevenPathDataLoader
from geometry.canonicalization import canonicalize_trajectory
from geometry.scout import SCOUT_GEOMETRY
from geometry.scout_generation import CONTRACT, CONTRACT_ID
from geometry.scout_training import (
    SCOUT_DEMO_TARGET_SEMANTICS, scout_map_known_mask, scout_mask_radius_meters,
    scout_saved_target, scout_stage1_training_contract,
    evaluate_scout_controls, generator_representation_points,
)
from posterior_pipeline import (
    _batch_curvature_limit, _require_demo_target_semantics,
    _require_stage1_data_contract, stage1_endpoint_curvature_auxiliary, load_model,
)
from train_flow import build_parser, validate_args
from map_config import SAFETY_COST_CONFIG


def fixture():
    angle = .4
    distance = np.linspace(-3., 3., 100)
    path = np.column_stack([distance*np.cos(angle), distance*np.sin(angle),
                            np.full(100, angle)]).astype(np.float32)
    rep = FirstOrderBoundaryConstrainedBSpline(dense_points=1001)
    state, fit = rep.fit_demonstration(path, curvature_limit=1.6)
    normal = np.array([.1, .2, .97], np.float32)
    normal /= np.linalg.norm(normal)
    tensor = np.zeros((100, 100, 4), np.float32)
    tensor[..., 1:4] = normal
    map_data = {
        'tensor': tensor, 'bounds': (-10., 10., -10., 10.), 'resolution': .2,
        'generation_contract': copy.deepcopy(CONTRACT),
        'scout_geometry': SCOUT_GEOMETRY.to_dict(),
        'normal_semantics': CONTRACT['normal_semantics'],
        'observed_mask': np.ones((100, 100), bool),
        'valid_mask': np.ones((100, 100), bool),
        'collision_points_file': 'collision_points.npz',
    }
    path_data = {
        'path': path, 'planner_dense_path': path.copy(), 'path_coordinates': state.numpy(), 'generation_contract': CONTRACT_ID,
        'generation_audit': {
            'valid': True, 'raw': {'valid': True}, 'training_curve': {'valid': True},
            'contract': copy.deepcopy(CONTRACT), 'training_start_pose': path[0].tolist(),
            'training_goal_pose': path[-1].tolist(), 'fit': asdict(fit),
        },
    }
    return map_data, path_data, rep


class ScoutTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map_data, cls.path_data, cls.rep = fixture()

    def loader(self, directory, map_data=None, path_data=None, **kwargs):
        env = Path(directory)/'env0'
        env.mkdir(exist_ok=True)
        for name, value in [('map.p', self.map_data if map_data is None else map_data),
                            ('path_0.p', self.path_data if path_data is None else path_data)]:
            with (env/name).open('wb') as handle:
                pickle.dump(value, handle)
        np.savez(env/'collision_points.npz', points=np.zeros((1, 3)))
        return UnevenPathDataLoader(['env0'], directory, data_protocol='scout',
                                   encode_path_coordinates=True, include_mask=True, **kwargs)

    def test_saved_target_is_reused_without_refitting_and_is_se2_invariant(self):
        with tempfile.TemporaryDirectory() as directory:
            loader = self.loader(directory)
            with patch.object(FirstOrderBoundaryConstrainedBSpline, 'fit_demonstration',
                              side_effect=AssertionError('No second fit allowed')):
                item = loader[0]
            physical = self.rep.evaluate(torch.from_numpy(self.path_data['path_coordinates']), item['physical_start_pose'],
                                         item['physical_goal_pose'])['position'][0]
            expected = canonicalize_trajectory(physical, item['physical_start_pose'], item['physical_goal_pose'])
            self.assertTrue(torch.allclose(expected, item['dense_target_trajectory'], atol=2e-5))
            self.assertEqual(item['map'].shape, (4, 120, 120))

    def test_physical_normal_is_rotated_not_xy_negated(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.loader(directory)[0]
            nx, ny, nz = self.map_data['tensor'][50, 50, 1:4]
            c, s = np.cos(.4), np.sin(.4)
            expected = torch.tensor([c*nx+s*ny, -s*nx+c*ny, nz], dtype=torch.float32)
            self.assertTrue(torch.allclose(item['map'][:3, 60, 60], expected, atol=1e-6))

    def test_new_visibility_envelope_is_not_the_legacy_point_circle(self):
        self.assertGreater(scout_mask_radius_meters(), .58)
        with tempfile.TemporaryDirectory() as directory:
            loader = self.loader(directory)
            self.assertEqual(loader.vehicle_radius_meters, scout_mask_radius_meters())

    def test_unknown_hole_is_not_restored_by_path_mask(self):
        map_data = copy.deepcopy(self.map_data)
        map_data['observed_mask'][45:55, 45:55] = False
        path_data = copy.deepcopy(self.path_data)
        path_data['mask'] = np.ones((100, 100), np.float32)
        with tempfile.TemporaryDirectory() as directory:
            loader = self.loader(directory, map_data, path_data)
            with self.assertRaisesRegex(ValueError, 'mask=0'):
                loader[0]

    def test_local_interpolation_not_large_unknown_holes(self):
        data = copy.deepcopy(self.map_data)
        data['observed_mask'][30, 30] = False
        data['observed_mask'][45:55, 45:55] = False
        known = scout_map_known_mask(data)
        self.assertEqual(known[30, 30], 1)
        self.assertEqual(known[50, 50], 0)

    def test_contract_changes_and_unadmitted_paths_are_rejected(self):
        data = copy.deepcopy(self.map_data)
        data['generation_contract']['curvature_limit_m_inv'] = 2.1
        with self.assertRaisesRegex(ValueError, 'contract'):
            scout_map_known_mask(data)
        path = copy.deepcopy(self.path_data)
        path['generation_audit']['training_curve']['valid'] = False
        with self.assertRaisesRegex(ValueError, 'audit'):
            scout_saved_target(path, self.rep)

    def test_scout_cannot_load_legacy_maps_or_legacy_stability(self):
        data = copy.deepcopy(self.map_data)
        del data['generation_contract']
        with tempfile.TemporaryDirectory() as directory:
            loader = self.loader(directory, data)
            with self.assertRaisesRegex(ValueError, 'mix legacy'):
                loader[0]
        with tempfile.TemporaryDirectory() as directory:
            loader = self.loader(directory, compute_stability_map=True)
            item = loader[0]
            self.assertIn('scout_env_path', item)
            self.assertNotIn('cost_map', item)

    def test_stored_target_is_checked_at_1p6_not_legacy_2p1(self):
        with patch.object(self.rep, 'audit_curvature', return_value=torch.full((1, 1001), 1.8)):
            with self.assertRaisesRegex(ValueError, '1.6 curvature'):
                scout_saved_target(self.path_data, self.rep)

    def test_curvature_limit_is_dataset_specific_not_a_global_rewrite(self):
        self.assertAlmostEqual(_batch_curvature_limit({}), SAFETY_COST_CONFIG.curvature_limit)
        self.assertAlmostEqual(_batch_curvature_limit({'curvature_limit': torch.tensor([1.6, 1.6])}), 1.6)
        self.assertAlmostEqual(_batch_curvature_limit({'curvature_limit': torch.tensor([2.1])}), 2.1, places=6)
        with self.assertRaisesRegex(ValueError, 'one finite positive'):
            _batch_curvature_limit({'curvature_limit': torch.tensor([1.6, 2.1])})

    def test_curvature_auxiliary_uses_the_scout_limit(self):
        class Model:
            def audit_trajectory_state_curvature(self, state, *_):
                return (1.8+state[:, 0, 0, None]).expand(-1, 1001)
        state = torch.zeros(1, 22, 2, requires_grad=True)
        condition = torch.zeros(1, 4)
        loss, rate, _ = stage1_endpoint_curvature_auxiliary(
            Model(), state, condition, condition, curvature_limit=1.6)
        self.assertEqual(float(rate), 0.)
        loss.backward()
        self.assertGreater(float(state.grad.abs().sum()), 0.)

    def test_checkpoints_cannot_cross_physics_protocols(self):
        checkpoint = {'data_protocol': 'scout', 'training_data_contract': scout_stage1_training_contract(),
                      'demo_target_semantics': SCOUT_DEMO_TARGET_SEMANTICS}
        _require_stage1_data_contract(checkpoint, 'scout')
        _require_demo_target_semantics(checkpoint, expected=SCOUT_DEMO_TARGET_SEMANTICS)
        with self.assertRaises(ValueError):
            _require_demo_target_semantics(checkpoint)  # Legacy Stage 2 must reject.
        with self.assertRaisesRegex(ValueError, 'protocol'):
            _require_stage1_data_contract({}, 'scout')
        _require_stage1_data_contract({}, 'legacy')

    def test_cli_keeps_random_interval_shelved_and_requires_new_output(self):
        parser = build_parser()
        with self.assertRaisesRegex(ValueError, 'new Scout output'):
            validate_args(parser.parse_args(['--data_protocol', 'scout']))
        args = parser.parse_args(['--data_protocol', 'scout', '--fileDir', 'data/scout_new'])
        validate_args(args)
        args.workflow = 'stage2'
        validate_args(args)
        args.stage2_objective = 'pmta_random_interval'
        with self.assertRaisesRegex(ValueError, 'endpoint Stage 2 only'):
            validate_args(args)

    def test_variable_generator_quadrature_transfers_the_control_polygon(self):
        data = copy.deepcopy(self.path_data)
        data['planner_dense_path'][:, :2] *= 3.
        data['path'] = data['planner_dense_path'].copy()
        count = generator_representation_points(data)
        self.assertGreater(count, 1001)
        source = FirstOrderBoundaryConstrainedBSpline(dense_points=count)
        state, fit = source.fit_demonstration(data['path'], curvature_limit=1.6)
        data['path_coordinates'] = state.numpy()
        data['generation_audit'].update(training_start_pose=data['path'][0].tolist(),
                                        training_goal_pose=data['path'][-1].tolist(), fit=asdict(fit))
        target = FirstOrderBoundaryConstrainedBSpline()
        converted, _, _ = scout_saved_target(data, target)
        start, goal = torch.from_numpy(data['path'][0]), torch.from_numpy(data['path'][-1])
        expected = source.decode_control_points(state, start, goal)
        actual = target.decode_control_points(converted, start, goal)
        self.assertTrue(torch.allclose(expected, actual, atol=2e-5))

    def test_legacy_evaluators_cannot_silently_load_a_scout_model(self):
        with patch('posterior_pipeline.torch.load', return_value={'data_protocol': 'scout'}):
            with self.assertRaisesRegex(ValueError, 'protocol'):
                load_model('unused.pth', torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
