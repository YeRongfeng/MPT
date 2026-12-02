import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from geometry.scout import (
    SCOUT_GEOMETRY,
    decode_saved_training_normals,
    footprint_grid_cells,
    footprint_points,
    footprint_raster,
    footprint_yaw_map,
    stability_yaw_map,
    support_margin,
    support_margin_torch,
)


class ScoutSupportTest(unittest.TestCase):
    def test_training_export_decode_restores_physical_plane_normal(self):
        physical = np.array([-.4, .2, 1.])
        # Source PCL normals can point either up or down before export.
        stored = np.stack([physical, -physical]) * [-1, -1, 1]
        np.testing.assert_allclose(decode_saved_training_normals(stored),
                                   np.stack([physical, physical]))

    def test_flat_ground_margin_and_derived_dimensions(self):
        g = SCOUT_GEOMETRY
        self.assertAlmostEqual(g.com_height_flat_ground_m, 0.22624381082183254)
        self.assertLess(g.contact_center_half_x_m, g.contact_center_half_y_m)
        self.assertAlmostEqual(float(support_margin([0, 0, 1], 0)),
                               g.contact_center_half_x_m - abs(g.com_base_xyz_m[0]))

    def test_longitudinal_and_lateral_tipping_boundaries(self):
        g = SCOUT_GEOMETRY
        pitch_limit = np.arctan((g.contact_center_half_x_m - g.com_base_xyz_m[0])
                               / g.com_height_flat_ground_m)
        roll_limit = np.arctan(g.contact_center_half_y_m / g.com_height_flat_ground_m)
        for limit, yaw in ((pitch_limit, 0), (roll_limit, np.pi / 2)):
            slopes = np.array([limit - .001, limit + .001])
            normals = np.column_stack([np.sin(slopes), np.zeros(2), np.cos(slopes)])
            measured = support_margin(normals, yaw)
            self.assertGreater(measured[0], 0)
            self.assertLess(measured[1], 0)

    def test_actual_world_yaw_matches_known_body_rotation(self):
        rotation = Rotation.from_euler("xyz", [.3, -.45, .8]).as_matrix()
        normal = rotation[:, 2]
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        g = SCOUT_GEOMETRY
        projection = np.asarray(g.com_base_xyz_m[:2]) - (
            g.com_height_flat_ground_m * rotation[2, :2] / rotation[2, 2]
        )
        expected = min(g.contact_center_half_x_m - abs(projection[0]),
                       g.contact_center_half_y_m - abs(projection[1]))
        self.assertAlmostEqual(float(support_margin(normal, yaw)), expected)

    def test_full_normal_sign_scale_and_yaw_periodicity(self):
        normal = np.array([.5, -.3, .7])
        yaw = np.array([-.9, .2, 1.2])
        baseline = support_margin(normal, yaw)
        np.testing.assert_allclose(support_margin(-3 * normal, yaw), baseline)
        np.testing.assert_allclose(support_margin(normal, yaw + 2 * np.pi), baseline)

    def test_invalid_normals_are_not_safe_flat_ground(self):
        normals = np.array([[0, 0, 0], [1, 0, 0], [np.nan, 0, 1]])
        self.assertTrue(np.isneginf(support_margin(normals, 0)).all())

    def test_yaw_map_preserves_non_square_map_axes(self):
        normals = np.tile([0., 0., 1.], (2, 3, 1))
        normals[0, 2] = [1., 0., .001]
        result = stability_yaw_map(normals, yaw_bins=8)
        self.assertEqual(result.shape, (2, 3, 8))
        self.assertTrue((result[0, 2] < 0).all())
        self.assertTrue((result[1, 0] > 0).all())

    def test_torch_numpy_agree_for_batched_normals_and_yaw(self):
        normals = np.array([[[.4, -.2, .8]], [[-.3, .5, -.7]]])
        yaw = np.linspace(-np.pi, np.pi, 13)
        expected = support_margin(normals, yaw)
        actual = support_margin_torch(torch.tensor(normals), torch.tensor(yaw))
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12)

    def test_differentiable_margin_has_correct_local_gradients(self):
        normals = torch.tensor([[.4, .2, .9]], dtype=torch.float64, requires_grad=True)
        yaw = torch.tensor([.6], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(support_margin_torch, (normals, yaw)))


class ScoutFootprintTest(unittest.TestCase):
    def test_arbitrary_pose_agrees_with_centered_raster(self):
        for yaw in (0., .371, np.pi / 2):
            raster = footprint_raster(yaw, .1)
            rr, cc, hit, inside = footprint_grid_cells([[0, 0, yaw]], (31, 31), (-1.55, -1.55), .1)
            actual = np.zeros((31, 31), bool)
            actual[rr[hit & inside], cc[hit & inside]] = True
            expected = np.zeros_like(actual)
            half = raster.shape[0] // 2
            expected[15-half:16+half, 15-half:16+half] = raster
            np.testing.assert_array_equal(actual, expected)

    def test_subcell_translation_is_not_rounded_to_cell_center(self):
        # Obstacle column 15 has left edge x=.5 in a 0.1 m raster.
        poses = np.array([[.0, .05, 0], [.05, .05, 0]])
        rr, cc, hit, inside = footprint_grid_cells(poses, (21, 21), (-1., -1.), .1)
        overlap = (hit & inside & (rr == 10) & (cc == 15)).any(1)
        np.testing.assert_array_equal(overlap, [False, True])

    def test_exact_yaw_is_not_rounded_to_nearest_yaw_bin(self):
        poses = np.array([[0., 0., .23], [0., 0., .23 + 2*np.pi]])
        rr, cc, hit, _ = footprint_grid_cells(poses, (31, 31), (-1.55, -1.55), .1)
        np.testing.assert_array_equal(hit[0], hit[1])

    def test_off_grid_vehicle_is_detected_even_if_center_is_inside(self):
        rr, cc, hit, inside = footprint_grid_cells([[.1, .5, 0]], (20, 20), (0., 0.), .1)
        self.assertTrue((hit & ~inside).any())

    def test_padding_is_monotone_and_not_a_body_collision(self):
        poses = [[0., .05, 0]]
        a = footprint_grid_cells(poses, (31, 31), (-1., -1.), .1)
        b = footprint_grid_cells(poses, (31, 31), (-1., -1.), .1, padding_m=.15)
        obstacle_hit = lambda result: bool((result[2] & result[3] & (result[0] == 10) & (result[1] == 16)).any())
        self.assertFalse(obstacle_hit(a))
        self.assertTrue(obstacle_hit(b))

    def test_shape_includes_wheels_and_is_not_the_bounding_box(self):
        points = footprint_points()
        self.assertAlmostEqual(np.ptp(points[:, 0]), .925)
        self.assertAlmostEqual(np.ptp(points[:, 1]), .58306 + .11653)
        self.assertEqual(len(SCOUT_GEOMETRY.footprint_rectangles_m), 6)
        self.assertEqual(len(points), 378)

    def test_quarter_turn_rotates_raster_and_half_turn_is_periodic(self):
        a = footprint_raster(0., .1)
        np.testing.assert_array_equal(footprint_raster(np.pi / 2, .1), a.T)
        np.testing.assert_array_equal(footprint_raster(np.pi, .1), a)

    def test_partial_cell_intersection_is_not_missed(self):
        raster = footprint_raster(0., .1)
        center = raster.shape[0] // 2
        # Cell spans x=.45..55 and intersects chassis ending at .4625.
        # A cell-center-only test would miss it.
        self.assertTrue(raster[center, center + 5])
        self.assertFalse(raster[center, center + 6])
        # The extreme bounding-box corner is not part of the union.
        self.assertFalse(raster[center + 4, center + 5])

    def test_free_map_boundary_and_unknown_are_not_traversable(self):
        free = np.ones((31, 31), dtype=bool)
        result = footprint_yaw_map(free, .1, yaw_bins=8)
        self.assertTrue(result[15, 15].all())
        self.assertFalse(result[0, 0].any())
        free[15, 15] = False
        self.assertFalse(footprint_yaw_map(free, .1, yaw_bins=8)[15, 15].any())

    def test_forward_obstacle_depends_on_vehicle_yaw(self):
        free = np.ones((41, 41), dtype=bool)
        # x=.5 cell intersects the nose at yaw=0, not the lateral side at pi/2.
        free[20, 25] = False
        result = footprint_yaw_map(free, .1, yaw_bins=4)
        self.assertFalse(result[20, 20, 2])  # yaw=0
        self.assertTrue(result[20, 20, 3])   # yaw=pi/2


if __name__ == "__main__":
    unittest.main()
