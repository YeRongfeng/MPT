"""Exercise the real generator methods without importing ROS or its map stack."""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


GENERATOR = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/terrain_dataset_generator.py')


class ServiceError(Exception):
    pass


class EndpointPrecheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(GENERATOR.read_text())
        source = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TerrainDatasetGenerator')
        selected = {'endpoint_pair_is_feasible', 'generate_pose_pair', 'interval_penalty',
                    'pose_pair_sampling_metrics', 'generate_next_path'}
        node = copy.deepcopy(source)
        node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in selected]
        cls.events = []
        cls.ros = SimpleNamespace(ServiceException=ServiceError,
            loginfo=lambda *args:None, logwarn=lambda *args:None,
            logfatal=lambda *args:None, logdebug=lambda *args:None,
            signal_shutdown=lambda reason:cls.events.append(reason))
        scope = {'np':np, 'math':math, 'rospy':cls.ros}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(GENERATOR),'exec'),scope)
        cls.Generator = scope['TerrainDatasetGenerator']

    def make_generator(self, poses, invalid_x=()):
        generator = self.Generator()
        generator.current_stable_pose_candidates = np.zeros((1,3), dtype=int)
        generator.current_planner_map_version = 1
        generator.current_env_id = 0
        generator.current_pose_sampling_profile = None
        generator.max_pose_distance = 20.
        generator.pose_sampling_max_attempts = len(poses)//2
        generator.endpoint_sampling_statistics = {'pairs_sampled':0,'pairs_checked':0,
            'pairs_rejected':0,'reason_counts':{},'sampling_exhausted':0}
        generator.retry_statistics = {'planning_failed':0}
        profile = dict(distance_class='medium',complexity_class='simple',
                       target_distance_range=[1.,2.],target_heading_mismatch_range_rad=[0.,2.])
        generator.pose_sampling_profile_for_current_path = lambda:dict(profile)
        feed = iter(poses)
        generator.pose_from_stable_candidate = lambda ignored:next(feed)

        def query(x,y,yaw):
            feasible = x not in invalid_x
            return SimpleNamespace(success=True,map_version=1,environment_id=0,
                endpoint_feasible=feasible,endpoint_rejections=[] if feasible else ['roughness'])

        generator.endpoint_query_service = query
        return generator

    def test_reject_then_resample_without_planning_failure(self):
        g = self.make_generator([(.1,0.,0.),(1.6,0.,0.),(.2,0.,0.),(1.7,0.,0.)],invalid_x=(.1,))
        self.assertEqual(g.generate_pose_pair(),((.2,0.,0.),(1.7,0.,0.)))
        self.assertEqual(g.endpoint_sampling_statistics['pairs_sampled'],2)
        self.assertEqual(g.endpoint_sampling_statistics['pairs_rejected'],1)
        self.assertEqual(g.endpoint_sampling_statistics['reason_counts'],{'start:roughness':1})
        self.assertEqual(g.retry_statistics['planning_failed'],0)
        self.assertTrue(g.current_pose_sampling_profile['strict_profile_match'])

    def test_fallback_never_uses_infeasible_best_pair(self):
        g = self.make_generator([(.1,0.,0.),(3.1,0.,0.),(.2,0.,0.),(4.2,0.,0.),(.3,0.,0.),(5.3,0.,0.)],invalid_x=(.1,))
        self.assertEqual(g.generate_pose_pair(),((.2,0.,0.),(4.2,0.,0.)))
        self.assertFalse(g.current_pose_sampling_profile['strict_profile_match'])
        self.assertEqual(g.endpoint_sampling_statistics['pairs_checked'],2)

    def test_exhaustion_returns_no_pair(self):
        g = self.make_generator([(.1,0.,0.),(1.6,0.,0.)],invalid_x=(.1,))
        self.assertIsNone(g.generate_pose_pair())
        self.assertEqual(g.endpoint_sampling_statistics['sampling_exhausted'],1)

    def test_map_mismatch_is_not_accepted(self):
        g = self.make_generator([(.1,0.,0.),(1.6,0.,0.)])
        g.current_planner_map_version = 2
        with self.assertRaisesRegex(RuntimeError,'map version'):
            g.generate_pose_pair()

    def test_both_endpoint_reasons_count_but_pair_once(self):
        g = self.make_generator([(.1,0.,0.),(1.6,0.,0.)],invalid_x=(.1,1.6))
        self.assertIsNone(g.generate_pose_pair())
        self.assertEqual(g.endpoint_sampling_statistics['pairs_rejected'],1)
        self.assertEqual(g.endpoint_sampling_statistics['reason_counts'],{'start:roughness':1,'goal:roughness':1})

    def test_no_feasible_pair_stops_worker_without_dispatch(self):
        g = self.make_generator([(.1,0.,0.),(1.6,0.,0.)],invalid_x=(.1,))
        g.waiting_for_result = False
        g.planner_is_connected = lambda:True
        g.planning_attempt_id = 0
        g.write_experiment_manifest = lambda:None
        self.events.clear()
        g.generate_next_path(None)
        self.assertEqual(g.experiment_status,'failed')
        self.assertIn('sampling_budget',g.experiment_failure_reason)
        self.assertEqual(g.planning_attempt_id,0)
        self.assertEqual(len(self.events),1)

    def test_query_failure_stops_worker_not_hanging_timer(self):
        g = self.make_generator([(.1,0.,0.),(1.6,0.,0.)])
        def unavailable(*args): raise ServiceError('offline')
        g.endpoint_query_service = unavailable
        g.waiting_for_result = False
        g.planner_is_connected = lambda:True
        g.write_experiment_manifest = lambda:None
        self.events.clear()
        g.generate_next_path(None)
        self.assertEqual(g.experiment_status,'failed')
        self.assertIn('endpoint_precheck_error',g.experiment_failure_reason)
        self.assertEqual(len(self.events),1)


if __name__ == '__main__':
    unittest.main()
