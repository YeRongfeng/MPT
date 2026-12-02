import unittest
import pickle
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

from geometry.scout_generation import (
    CONTRACT, ScoutGenerationAudit, compute_scout_yaw_bins,
)


def flat_grid():
    zeros = np.zeros((60, 60), dtype=np.float32)
    return {"elevation": zeros, "normal_x": zeros, "normal_y": zeros,
            "normal_z": np.ones_like(zeros), "bounds": (-3., 3., -3., 3.),
            "resolution": .1, "valid_mask": np.ones_like(zeros, bool),
            "observed_mask": np.ones_like(zeros, bool)}


def ground_cloud():
    xx, yy = np.meshgrid(np.arange(-2.95, 3, .1), np.arange(-2.95, 3, .1))
    return np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])


def straight():
    return np.column_stack([np.linspace(-1., 1., 100), np.zeros((100, 2))])


class ScoutGenerationTest(unittest.TestCase):
    def test_active_profile_restores_saved_legacy_search_and_optimizer(self):
        import yaml
        profile = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/params/scout_data_generation.yaml')
        p = yaml.safe_load(profile.read_text())
        self.assertEqual(p['alm_traj_opt']['max_kap'], CONTRACT['optimizer_curvature_limit_m_inv'])
        self.assertEqual(p['alm_traj_opt']['curvature_regularization'], CONTRACT['optimizer_curvature_regularization'])
        self.assertEqual(p['alm_traj_opt']['int_K'], CONTRACT['optimizer_integration_samples'])
        self.assertEqual(p['manager']['admission_curvature_limit'], CONTRACT['curvature_limit_m_inv'])
        legacy = yaml.safe_load(profile.with_name('data_generation_fixed.yaml').read_text())
        for group in ('kino_astar', 'alm_traj_opt', 'manager'):
            expected = dict(legacy[group])
            if group == 'kino_astar':
                expected['max_nodes'] = 0  # Original code default uses XY grid size.
            elif group == 'alm_traj_opt':
                expected['curvature_regularization'] = .01  # Original code default.
            else:
                expected['audit_samples'] = 1001  # Independent admission remains.
                expected['admission_curvature_limit'] = 1.6
            self.assertEqual(p[group], expected, group)
        self.assertEqual(p['kino_astar']['yaw_resolution'], CONTRACT['search_yaw_resolution_rad'])
        self.assertEqual(p['kino_astar']['max_nodes'], CONTRACT['search_max_nodes'])
        self.assertEqual(p['kino_astar']['collision_interval'], CONTRACT['search_collision_spacing_m'])
        self.assertEqual(p['kino_astar']['max_steer'], CONTRACT['search_max_steer_rad'])
        self.assertEqual(p['alm_traj_opt']['max_iter'], CONTRACT['optimizer_outer_iterations'])
        self.assertEqual(p['alm_traj_opt']['max_vel'], CONTRACT['planner_max_speed_mps'])
        self.assertAlmostEqual(p['kino_astar']['max_vel']*p['kino_astar']['time_interval'], .6)
        # Evaluate the real generator's startup contract mapping without ROS.
        # This catches stale field names before launching map generation.
        import ast
        source = profile.parent.parent/'scripts/terrain_dataset_generator.py'
        mapping = next(node.value for node in ast.walk(ast.parse(source.read_text()))
                       if isinstance(node, ast.Assign) and any(
                           isinstance(target, ast.Name) and target.id == 'expected_params'
                           for target in node.targets))
        expected_params = eval(compile(ast.Expression(mapping), str(source), 'eval'),
                               {'SCOUT_CONTRACT': CONTRACT})
        for key, expected in expected_params.items():
            group, name = key.split('/')
            self.assertEqual(p[group][name], expected, key)
    def test_normal_sign_and_slope_cap(self):
        angle = np.deg2rad(40)
        n = np.array([[[np.sin(angle), 0, np.cos(angle)]]])
        self.assertFalse(compute_scout_yaw_bins(n[..., 0], n[..., 1], n[..., 2]).any())
        safe = np.array([[[.1, .2, .97]]])
        np.testing.assert_array_equal(compute_scout_yaw_bins(*np.moveaxis(safe, -1, 0)),
                                      compute_scout_yaw_bins(*np.moveaxis(-safe, -1, 0)))

    def test_straight_flat_path_admits_training_curve_and_ground_contact(self):
        path = straight()
        audit = ScoutGenerationAudit(flat_grid(), ground_cloud())
        result, state = audit.audit_path(path, path[0], path[-1])
        self.assertTrue(result["valid"], result)
        self.assertEqual(state.shape[-2:], (22, 2))
        self.assertGreaterEqual(result["training_curve"]["samples"], 1001)

    def test_body_obstacle_rejected_but_high_canopy_not_flattened(self):
        audit = ScoutGenerationAudit(flat_grid(), np.vstack([ground_cloud(), [0., 0., .25]]))
        self.assertIn("point_collision", audit.audit_poses([[0., 0., 0.]])["reason"])
        audit = ScoutGenerationAudit(flat_grid(), np.vstack([ground_cloud(), [0., 0., 3.]]))
        self.assertTrue(audit.audit_poses([[0., 0., 0.]])["valid"])

    def test_unknown_side_cell_and_body_outside_rejected(self):
        grid = flat_grid()
        grid["observed_mask"][26:35, 26:35] = False
        audit = ScoutGenerationAudit(grid, ground_cloud())
        self.assertEqual(audit.audit_poses([[0., 0., 0.]])["reason"], "body_unknown_coverage")
        audit = ScoutGenerationAudit(flat_grid(), ground_cloud())
        self.assertEqual(audit.audit_poses([[2.9, 0., 0.]])["reason"], "body_outside_map")

    def test_endpoint_and_sideways_yaw_not_silently_refitted(self):
        path = straight()
        audit = ScoutGenerationAudit(flat_grid(), ground_cloud())
        report, _ = audit.audit_path(path, path[0]+[.1, 0, 0], path[-1])
        self.assertEqual(report["reason"], "start_pose")
        path[:, 2] = .5
        report, _ = audit.audit_path(path, path[0], path[-1])
        self.assertEqual(report["reason"], "tangent_yaw")

    def test_occupancy_rejects_whole_body_crossing_unknown_or_low_obstacle(self):
        grid = flat_grid()
        grid["observed_mask"][26:35, 26:35] = False
        audit = ScoutGenerationAudit(grid, ground_cloud())
        occ = audit.planner_occupancy(36)
        self.assertEqual(occ.shape, (60, 60, 36))
        self.assertFalse(occ[30, 32].any())

    def test_small_local_interpolation_is_distinct_from_large_unknown_hole(self):
        grid = flat_grid()
        grid['observed_mask'][30, 30] = False
        audit = ScoutGenerationAudit(grid, ground_cloud())
        self.assertFalse(audit.observed[30, 30])
        self.assertTrue(audit.known[30, 30])

    def test_missing_collision_cloud_not_reported_clear(self):
        with self.assertRaisesRegex(ValueError, "collision cloud"):
            ScoutGenerationAudit(flat_grid(), np.empty((0, 3)))

    def test_excessive_training_curvature_rejected(self):
        angle = np.linspace(0, np.pi/2, 100)
        path = np.column_stack([.1*np.sin(angle), .1*(1-np.cos(angle)), angle])
        audit = ScoutGenerationAudit(flat_grid(), ground_cloud())
        result, _ = audit.audit_path(path, path[0], path[-1])
        self.assertFalse(result['valid'])
        self.assertEqual(result['reason'], 'training_curvature')

    def test_training_curve_gets_its_own_physics_audit(self):
        path = straight()
        audit = ScoutGenerationAudit(flat_grid(), ground_cloud())
        with mock.patch.object(audit, 'audit_poses', side_effect=[
                {'valid': True}, {'valid': False, 'reason': 'point_collision:test'}]) as check:
            result, _ = audit.audit_path(path, path[0], path[-1])
        self.assertEqual(check.call_count, 2)
        self.assertEqual(result['reason'], 'training:point_collision:test')

    def test_new_dataset_cannot_silently_use_legacy_training_labels(self):
        from dataLoader_dit import UnevenPathDataLoader
        with tempfile.TemporaryDirectory() as directory:
            env = Path(directory)/'env0'
            env.mkdir()
            with (env/'map.p').open('wb') as stream:
                pickle.dump({'generation_contract': CONTRACT}, stream)
            loader = UnevenPathDataLoader.__new__(UnevenPathDataLoader)
            loader.env_static_cache = {}
            loader.dataFolder = directory
            with self.assertRaisesRegex(ValueError, 'Scout'):
                loader._get_env_static_data('env0')


if __name__ == "__main__":
    unittest.main()
