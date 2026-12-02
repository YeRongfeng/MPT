import unittest

import numpy as np

from simulation.scout_physics_audit import path_margin, plane_margin


class ScoutPlaneProxyTest(unittest.TestCase):
    def setUp(self):
        self.geometry = {
            "com_height_flat_ground_m": 0.226,
            "com_base_xyz_m": [0., 0., 0.],
            "contact_center_half_x_m": 0.249,
            "contact_center_half_y_m": 0.29153,
        }

    def test_longitudinal_gravity_projection_matches_tipping_threshold(self):
        critical = np.arctan(0.249 / 0.226)
        slopes = np.array([critical - .01, critical + .01])
        normals = np.column_stack([np.sin(slopes), np.zeros(2), np.cos(slopes)])
        margins = plane_margin(normals, np.zeros(2), self.geometry)
        self.assertGreater(margins[0], 0.)
        self.assertLess(margins[1], 0.)

    def test_opposite_pcl_normal_signs_do_not_create_fake_vertical_wall(self):
        normal = np.array([.5, 0., np.sqrt(.75)])
        terrain = np.broadcast_to(normal, (2, 2, 3)).copy()
        terrain[:, 1] *= -1
        path = np.array([[-.5, 0., 0.], [.5, 0., 0.]])
        measured = path_margin(path, terrain, self.geometry, bounds=(-1, 1, -1, 1))
        expected = .249 - .226 / np.sqrt(3)
        self.assertTrue(measured["plane_stability_pass"])
        self.assertAlmostEqual(measured["minimum_plane_margin_m"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
