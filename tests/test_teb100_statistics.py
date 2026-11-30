import importlib.util
import unittest
from pathlib import Path

import numpy as np

from simulation.run_teb100_20261103 import first_valid_prefix
from simulation.teb100_summary import repeated_success, task_bootstrap_interval


class FrozenComparisonTest(unittest.TestCase):
    def test_incomplete_prefix_cannot_select_later_easy_tasks(self):
        candidates = [dict(task_id=i) for i in range(5)]
        results = {0:dict(valid=True), 2:dict(valid=True), 3:dict(valid=True)}
        self.assertIsNone(first_valid_prefix(candidates, results, 2))
        results[1] = dict(valid=False)
        self.assertEqual([r['task_id'] for r in first_valid_prefix(candidates, results, 2)], [0,2])

    def test_no_path_stays_in_all_three_replay_denominators(self):
        plans = [dict(found=True,path=[[0,0],[1,1]]), dict(found=False,path=None)]
        rows = [[dict(status='succeeded'),dict(status='failed'),dict(status='succeeded')], [None,None,None]]
        matrix = repeated_success(plans, rows)
        self.assertEqual(matrix.shape, (2,3))
        self.assertAlmostEqual(matrix.mean(), 2/6)
        rows[0][1] = None
        with self.assertRaises(ValueError):
            repeated_success(plans, rows)

    def test_task_bootstrap_preserves_constant_paired_difference(self):
        self.assertTrue(np.allclose(task_bootstrap_interval(np.full(100,1/3)), [1/3,1/3]))

    def test_method_rotation_balances_execution_position(self):
        path = Path(__file__).resolve().parents[1]/'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py'
        spec = importlib.util.spec_from_file_location('batch', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        methods = ['a','b','c','d']
        orders = [module.method_order(methods,i,0) for i in range(4)]
        for position in range(4):
            self.assertEqual({o[position] for o in orders}, set(methods))


if __name__ == '__main__':
    unittest.main()
