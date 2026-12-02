import unittest

import numpy as np

from bspline_utils import create_bspline_geometry_matrices
from simulation.analyze_forest_overfit_curvature import curvature_peak_control_jacobian, geometry


class OverfitCurvatureAnalysisTest(unittest.TestCase):
    def test_peak_control_jacobian_matches_finite_difference(self):
        matrices = create_bspline_geometry_matrices(201, 26, 3)
        knots = matrices[3]
        g = np.array([knots[i+1:i+4].mean() for i in range(26)])
        controls = np.repeat(np.c_[10*g, .4*np.sin(2*np.pi*g)][None], 3, axis=0)
        peak = np.array([0, 75, 200])
        analytic = curvature_peak_control_jacobian(controls, matrices, peak)
        for j in (0, 1, 9, 20, 21):
            for axis in (0, 1):
                plus, minus = controls.copy(), controls.copy()
                plus[:, j+2, axis] += 1e-6
                minus[:, j+2, axis] -= 1e-6
                upper = geometry(plus, matrices)[5][np.arange(3), peak]
                lower = geometry(minus, matrices)[5][np.arange(3), peak]
                np.testing.assert_allclose((upper-lower)/2e-6, analytic[:, j, axis],
                                           rtol=1e-5, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
