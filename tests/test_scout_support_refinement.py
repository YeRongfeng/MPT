import unittest

import numpy as np

from geometry.scout import SCOUT_GEOMETRY
from simulation.scout_support_calibration import predicted_safe
from simulation.scout_support_refinement import (
    development_plan, fit_candidate, joint_safe, maximum_area_rectangle, validation_plan,
)


class SupportRefinementTest(unittest.TestCase):
    def test_development_is_48_cases(self):
        self.assertEqual(len(development_plan()["cases"]), 48)

    def test_rectangle_corners_cannot_exceed_radial_slope_limit(self):
        p = maximum_area_rectangle(39.)
        radius = p["h_m"]*np.tan(np.deg2rad(39.))
        for sx in (-1, 1):
            for sy in (-1, 1):
                radius_corner = np.linalg.norm([sx*p["a_m"]-SCOUT_GEOMETRY.com_base_xyz_m[0], sy*p["b_m"]])
                self.assertLessEqual(radius_corner, radius+1e-12)
        # Perturb the analytic maximizer along the circle: neither area improves.
        d = abs(SCOUT_GEOMETRY.com_base_xyz_m[0])
        for shift in (-.001, .001):
            a = p["a_m"]+shift
            b = np.sqrt(radius**2-(a+d)**2)
            self.assertLess(a*b, p["a_m"]*p["b_m"])

    def test_any_failure_limits_slope_and_validation_is_frozen(self):
        plan = development_plan()
        rows = [{**r, "valid_reset": True, "passed": r["angle_deg"] <= 40} for r in plan["cases"]]
        candidate = fit_candidate({"trials": []}, {"scope": plan["scope"], "trials": rows})
        self.assertEqual(candidate["recommended"]["slope_cap_deg"], 39.)
        validation = validation_plan(candidate)
        self.assertEqual(len(validation["cases"]), 40)
        old_headings = set(plan["scope"]["development_headings_deg"]+[30, 60, 210, 240])
        self.assertFalse(old_headings & {r["heading_plane_deg"] for r in validation["cases"]})
        self.assertEqual(validation["frozen_candidate"], candidate)
        self.assertEqual(sum(predicted_safe(r, candidate["rectangle_only"]) for r in validation["cases"]), 16)
        self.assertEqual(sum(joint_safe(r, candidate["recommended"]) for r in validation["cases"]), 32)


if __name__ == "__main__":
    unittest.main()
