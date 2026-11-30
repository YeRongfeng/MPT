import unittest

import numpy as np

from simulation.scout_curvature_calibration import (
    angular_command, fit_response, reference_xy, scope, select_candidate, fit_xy_curvature,
    dynamics_scope, forward_bias, select_dynamics_candidate,
)


class CurvatureCalibrationTest(unittest.TestCase):
    def test_arc_has_requested_geometric_curvature(self):
        s = np.linspace(0, 1, 10001)
        xy = np.array([reference_xy(x, 1.6)[0] for x in s])
        v = np.gradient(xy, s, axis=0)
        a = np.gradient(v, s, axis=0)
        k = np.abs(v[:, 0]*a[:, 1]-v[:, 1]*a[:, 0])/np.linalg.norm(v, axis=1)**3
        np.testing.assert_allclose(k[3:-3], 1.6, atol=1e-6)

    def test_s_is_position_and_heading_continuous(self):
        left = reference_xy(.5-1e-8, 2., 's')
        right = reference_xy(.5+1e-8, 2., 's')
        np.testing.assert_allclose(left[0], right[0], atol=3e-8)
        self.assertAlmostEqual(left[1], right[1])
        self.assertEqual(left[2], -right[2])
        self.assertAlmostEqual(reference_xy(1, 2., 's')[1], 0.)

    def test_measured_xy_circle_is_not_replaced_with_body_yaw_rate(self):
        xy = np.array([reference_xy(s, -1.6)[0] for s in np.linspace(.2, 1, 100)])+[4., -3.]
        fit = fit_xy_curvature(xy)
        self.assertAlmostEqual(fit['absolute_curvature_m_inv'], 1.6)
        self.assertLess(fit['radial_rmse_m'], 1e-12)

    def test_signed_response_is_measured_and_saturation_visible(self):
        rows = [{'valid_reset': True, 'mode': 'identify', 'command_omega_radps': w,
                 'steady_v_forward_mps': .1, 'steady_omega_normal_radps': 2*w}
                for w in scope()['identify_command_omegas_radps']]
        fit = fit_response(rows)
        self.assertAlmostEqual(angular_command(.16, fit)[0], .08)
        self.assertAlmostEqual(angular_command(-.16, fit)[0], -.08)
        self.assertTrue(angular_command(.3, fit)[1])
        rows[-1]['steady_omega_normal_radps'] = -.01
        with self.assertRaises(ValueError):
            fit_response(rows)

    def test_selection_stops_at_first_failed_candidate_and_keeps_reserve(self):
        rows = [{'curvature_m_inv': k, 'passed': k != 2.5}
                for k in scope()['candidate_curvatures_m_inv'] for _ in range(4)]
        chosen = select_candidate(rows, scope())
        self.assertEqual(chosen['largest_contiguous_tested_m_inv'], 2.)
        self.assertEqual(chosen['curvature_m_inv'], 1.6)
        self.assertNotEqual(chosen['status'], 'validated')

    def test_plant_selection_and_signed_translation_coupling_are_separate(self):
        rows = [{'curvature_m_inv': k, 'passed': k < 3.}
                for k in dynamics_scope()['candidate_curvatures_m_inv'] for _ in range(2)]
        self.assertEqual(select_dynamics_candidate(rows, dynamics_scope())['curvature_m_inv'], 2.)
        identified = [{'command_omega_radps': w, 'steady_v_forward_mps': .1+.4*w}
                      for w in [-.1, 0., .1]]
        self.assertAlmostEqual(forward_bias(.05, identified), .02)
        self.assertAlmostEqual(forward_bias(-.05, identified), -.02)


if __name__ == '__main__':
    unittest.main()
