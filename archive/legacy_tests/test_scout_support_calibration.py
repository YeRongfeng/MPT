import unittest

import numpy as np

from simulation.scout_support_calibration import (
    boundary_repeats, calibration_scope, confusion, fit_cases,
    fit_effective_parameters, gravity_projection, validation_cases,
)


def row(angle, heading=45, mode="hold", passed=True, split="fit"):
    return {"split": split, "angle_deg": angle, "heading_plane_deg": heading,
            "mode": mode, "repeat": 0, "passed": passed, "valid_reset": True}


class EffectiveSupportCalibrationTest(unittest.TestCase):
    def test_scope_has_bounded_disjoint_validation_headings(self):
        scope = calibration_scope()
        self.assertEqual(len(fit_cases(scope)), 60)
        self.assertEqual(len(validation_cases(scope)), 32)
        self.assertFalse(set(scope["fit_headings_plane_deg"]) & set(scope["validation_headings_plane_deg"]))
        self.assertEqual(scope["max_trials"], 60+24+32)

    def test_projection_uses_plane_heading_not_world_yaw(self):
        actual = gravity_projection(45, 45)
        expected = [.000614281728230774+.22624381082183254/np.sqrt(2),
                    -.22624381082183254/np.sqrt(2)]
        np.testing.assert_allclose(actual, expected)

    def test_fit_rejects_observed_failure_and_preserves_flat(self):
        rows = [row(0), row(30), row(45, passed=False)]
        fit = fit_effective_parameters(rows, calibration_scope())
        self.assertEqual(fit["status"], "fit_complete")
        self.assertEqual(fit["fit_confusion"]["predicted_safe_actual_failed"], 0)
        self.assertGreater(fit["fit_confusion"]["predicted_safe"], 0)
        self.assertLess(fit["parameters"]["a_m"], .249)
        self.assertAlmostEqual(fit["parameters"]["a_m"]/fit["parameters"]["b_m"], .249/.29153)

    def test_validation_outcomes_cannot_change_fit(self):
        rows = [row(0), row(30), row(45, passed=False)]
        baseline = fit_effective_parameters(rows, calibration_scope())
        with_validation = fit_effective_parameters(rows+[row(0, passed=False, split="validation")], calibration_scope())
        self.assertEqual(baseline, with_validation)
        self.assertEqual(confusion([row(0, passed=False, split="validation")], baseline["parameters"])["predicted_safe_actual_failed"], 1)

    def test_no_failure_does_not_identify_a_safety_boundary(self):
        self.assertIsNone(fit_effective_parameters([row(0), row(40)], calibration_scope())["parameters"])

    def test_failed_flat_baseline_is_not_explained_by_shrinking_support(self):
        fit = fit_effective_parameters([row(0, passed=False), row(45, passed=False)], calibration_scope())
        self.assertEqual(fit["status"], "invalid_flat_baseline")
        self.assertIsNone(fit["parameters"])

    def test_repeat_selection_does_not_use_validation(self):
        rows = [row(0), row(30), row(40), row(45, passed=False), row(50, passed=False)]
        extras = boundary_repeats(rows, calibration_scope())
        self.assertEqual({r["angle_deg"] for r in extras}, {40, 45})


if __name__ == "__main__":
    unittest.main()
