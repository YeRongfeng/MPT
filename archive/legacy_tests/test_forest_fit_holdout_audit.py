import unittest

import numpy as np
import torch

from bspline_utils import create_bspline_geometry_matrices
from simulation.audit_forest_fit_holdout import audit_controls


class ForestFitHoldoutAuditTest(unittest.TestCase):
    def setUp(self):
        self.matrices = create_bspline_geometry_matrices(1001, 26, 3)
        knots = self.matrices[3]
        self.g = np.array([knots[i+1:i+4].mean() for i in range(26)])
        self.controls = np.c_[-2+4*self.g, np.full(26, 1.1)]
        self.path = np.c_[np.linspace(-2, 2, 100), np.full(100, 1.1), np.zeros(100)]
        self.map = dict(valid_mask=np.ones((100, 100), bool), resolution=.2,
                        bounds=(-10, 10, -10, 10))
        self.cost = torch.ones((100, 100, 36), dtype=torch.float32)

    def audit(self):
        return audit_controls(self.controls, self.path, self.map, self.cost, self.matrices)

    def test_known_map_uses_y_rows_x_columns(self):
        self.assertTrue(self.audit()['provisional_training_target_ok'])
        self.map['valid_mask'][50, 55] = False
        self.assertTrue(self.audit()['original_map_valid_ok'])
        self.map['valid_mask'][55, 50] = False
        row = self.audit()
        self.assertFalse(row['original_map_valid_ok'])
        self.assertFalse(row['provisional_training_target_ok'])

    def test_quality_gate_can_reject_physically_passing_curve(self):
        self.controls[2:-2, 1] += .2*np.sin(np.pi*self.g[2:-2])**2
        row = self.audit()
        self.assertTrue(row['hard_ok'])
        self.assertGreater(row['position_max_deviation_m'], .15)
        self.assertFalse(row['quality_ok'])
        self.assertFalse(row['provisional_training_target_ok'])


if __name__ == '__main__':
    unittest.main()
