import unittest

import numpy as np
import torch

from baselines.vehicle_path_backend import VehiclePathBackend


class VehicleBackendTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.backend = VehiclePathBackend(torch.ones(100, 100, 36), torch.ones(100, 100), max_iterations=0)

    def test_task_headings_override_frontend_tangents_in_actual_geometry(self):
        path = np.column_stack((np.linspace(-2, 2, 80), np.zeros(80)))
        original = path.copy()
        start, goal = [-2, 0, -0.7], [2, 0, 1.2]
        state, _, _ = self.backend.fit(path, start, goal)
        metrics, output = self.backend.evaluate(state, start, goal)
        np.testing.assert_array_equal(path, original)
        np.testing.assert_allclose(output[[0, -1]], [start, goal], atol=2e-5)
        self.assertTrue(metrics['endpoint_yaw_ok'])

    def test_feasible_path_is_unchanged_without_optimizer_steps(self):
        backend = VehiclePathBackend(torch.ones(100, 100, 36), torch.ones(100, 100), max_iterations=80)
        start, goal = [-2, 0, 0], [2, 0, 0]
        state, _, _ = backend.fit(np.column_stack((np.linspace(-2, 2, 80), np.zeros(80))), start, goal)
        corrected, iterations, _ = backend.correct(state, start, goal)
        self.assertEqual(iterations, 0)
        self.assertTrue(torch.equal(state, corrected))
        self.assertTrue(backend.evaluate(corrected, start, goal)[0]['returned_feasible'])

    def test_failure_keeps_requested_heading_and_is_not_returned_as_success(self):
        backend = VehiclePathBackend(-torch.ones(100, 100, 36), torch.ones(100, 100), max_iterations=2)
        start, goal = [-2, 0, 0], [2, 0, 0.5]
        state, _, _ = backend.fit(np.column_stack((np.linspace(-2, 2, 80), np.zeros(80))), start, goal)
        corrected, iterations, _ = backend.correct(state, start, goal)
        metrics, output = backend.evaluate(corrected, start, goal)
        self.assertEqual(iterations, 2)
        self.assertFalse(metrics['returned_feasible'])
        np.testing.assert_allclose(output[[0, -1]], [start, goal], atol=2e-5)


if __name__ == '__main__':
    unittest.main()
