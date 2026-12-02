import unittest

import numpy as np

from baselines.audit_terrain_constraint_attribution import mask_sources
from baselines.run_route_choice_pair import grade_terrain_branch
from path_inputs import erode_mask_for_vehicle
from uav_mask import generate_uav_observation_layers, generate_uav_observation_mask


class ConstraintAttributionTests(unittest.TestCase):
    def test_assess_terrain_branch_only_after_an_xy_valid_crossing(self):
        upper = [dict(region="upper", eastward=True)]
        self.assertEqual(grade_terrain_branch(upper, True, "lower"), ("assessable", True))
        self.assertEqual(grade_terrain_branch(upper, True, "upper"), ("assessable", False))
        self.assertEqual(grade_terrain_branch(upper, False, "lower"), ("not_assessable_xy_forbidden", None))
        self.assertEqual(grade_terrain_branch(upper, True, None), ("flat_control", None))

    def test_footprint_can_touch_disk_while_center_stays_in_observed_free_cells(self):
        observed = np.ones((120,120), bool)
        obstacle = np.zeros_like(observed)
        obstacle[60,61] = True
        layers = dict(domain=observed, observed=observed, obstacle=obstacle, observed_center=observed,
                      obstacle_free_center=erode_mask_for_vehicle(~obstacle).astype(bool))
        result = mask_sources(np.array([[.05,.05],[.15,.05]]),layers)
        self.assertFalse(result["xy_mask_ok"])
        self.assertTrue(result["footprint_reaches_synthetic_disk"])
        self.assertFalse(result["enters_synthetic_disk_cell"])
        self.assertFalse(result["footprint_reaches_unobserved"])

    def test_exposed_raw_layers_reproduce_mask_and_metadata(self):
        xy=np.array([[-4.,0.],[4.,0.]])
        for p in (0.,1.):
            observed,obstacle,meta=generate_uav_observation_layers((100,100),xy,46,p_mask=p)
            mask,original_meta=generate_uav_observation_mask((100,100),xy,46,p_mask=p,return_metadata=True)
            np.testing.assert_array_equal(mask,observed & ~obstacle)
            self.assertEqual(meta,original_meta)


if __name__ == "__main__":
    unittest.main()
