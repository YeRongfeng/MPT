import unittest

import numpy as np

from simulation.scout_steady_curvature import analyze, circle_fit, initial_plan, rescaled_plan, scope, select


def samples(speed=.1, curvature=1., changing_speed=False):
    t = np.linspace(0, 25, 1001)
    distance = speed*t
    if changing_speed:
        distance += speed*.6*np.maximum(t-15, 0)
    return [{'t': float(a), 'x': float(np.sin(curvature*s)/curvature),
             'y': float((1-np.cos(curvature*s))/curvature), 'roll': 0., 'pitch': 0.}
            for a, s in zip(t, distance)]


class SteadyCurvatureTest(unittest.TestCase):
    def test_circle_radius_and_actual_speed_are_geometric(self):
        measured = analyze(samples(curvature=-1.6), scope())
        self.assertTrue(measured['stable_circle'], measured)
        self.assertTrue(measured['in_actual_speed_band'])
        self.assertAlmostEqual(measured['circle']['radius_m'], 1/1.6)
        self.assertAlmostEqual(measured['circle']['signed_curvature_m_inv'], -1.6)
        self.assertAlmostEqual(measured['circle']['geometric_speed_mps'], .1)

    def test_speed_outside_band_is_not_declared_unable_to_turn(self):
        measured = analyze(samples(speed=.2), scope())
        self.assertTrue(measured['stable_circle'])
        self.assertFalse(measured['in_actual_speed_band'])

    def test_changing_speed_is_detected_even_on_exact_circle(self):
        measured = analyze(samples(changing_speed=True), scope())
        self.assertIn('speed_not_steady', measured['steady_failure_reasons'])

    def test_straight_line_cannot_identify_circle(self):
        with self.assertRaises(ValueError):
            circle_fit([{'t': t, 'x': .1*t, 'y': 0.} for t in np.linspace(0, 25, 100)])

    def test_rescale_preserves_constant_input_ratio_not_claiming_fixed_actual_speed(self):
        row = {**initial_plan()['cases'][0], 'steady_circle': {'circle': {'geometric_speed_mps': .2}}}
        plan = rescaled_plan({'trials': [row]})
        case = plan['cases'][0]
        self.assertAlmostEqual(case['command_v_mps'], .05)
        self.assertAlmostEqual(case['command_omega_radps'], .02)
        self.assertEqual(plan['stage'], 'one_open_loop_speed_rescaling')

    def test_candidate_requires_both_directions_speed_band_and_reserve(self):
        row = {'passed': True, 'command_v_mps': .1, 'command_omega_radps': .1, 'input_level': 1}
        positive = {**row, 'direction': 1, 'steady_circle': {'in_actual_speed_band': True, 'circle': {'absolute_curvature_m_inv': 2.6}}}
        negative = {**row, 'direction': -1, 'steady_circle': {'in_actual_speed_band': True, 'circle': {'absolute_curvature_m_inv': 2.1}}}
        self.assertIsNone(select({'scope': scope(), 'trials': [positive]})['curvature_m_inv'])
        selected = select({'scope': scope(), 'trials': [positive, negative]})
        self.assertEqual(selected['curvature_m_inv'], 1.6)
        self.assertFalse(selected['mechanical_limit_identified'])


if __name__ == '__main__':
    unittest.main()
