import unittest

import numpy as np

from simulation.run_scout_sim_dataset_pilot import heightfield_crop
from simulation.run_scout_sim_raw_pilot import crop_raw


class SimDatasetCropTests(unittest.TestCase):
    def test_raw_crop_is_reproducible_and_preserves_original_xyz(self):
        axis = np.arange(-20., 20.01, .2)
        x, y = np.meshgrid(axis, axis)
        points = np.column_stack([x.ravel(), y.ravel(), np.arange(x.size)/1000.])
        exact, padded, metadata = crop_raw(points, np.random.default_rng(20261019))
        again, _, _ = crop_raw(points, np.random.default_rng(20261019))
        np.testing.assert_array_equal(exact, again)
        self.assertGreater(len(padded), len(exact))
        self.assertTrue((np.abs(exact[:, :2]) < 10.).all())
        yaw = metadata['yaw_rad']
        c, s = np.cos(yaw), np.sin(yaw)
        original = exact.copy()
        original[:, :2] = exact[:, :2] @ np.array([[c, s], [-s, c]]) + metadata['center_in_raw_source_frame']
        indices = np.rint(original[:, 2]*1000).astype(int)
        np.testing.assert_allclose(original, points[indices], atol=1e-12)

    def test_metric_crop_preserves_height_and_derivative(self):
        axis = -20.+(np.arange(100)+.5)*.4
        x, y = np.meshgrid(axis, axis)
        tensor = np.zeros((100, 100, 4), np.float32)
        tensor[..., 0] = .1*x+.2*y+5.
        # Old normal channels are deliberately inconsistent; the height field
        # defines this diagnostic surface, rather than guessing legacy signs.
        tensor[..., 1:] = -1.
        elevation, normal, points, conversion = heightfield_crop(
            dict(tensor=tensor, bounds=(-20., 20., -20., 20.), resolution=.4))
        target = -10.+(np.arange(100)+.5)*.2
        tx, ty = np.meshgrid(target, target)
        np.testing.assert_allclose(elevation, .1*tx+.2*ty+5., atol=1e-6)
        expected_normal = np.array([-.1, -.2, 1.]) / np.sqrt(1.05)
        np.testing.assert_allclose(normal, np.broadcast_to(expected_normal, normal.shape), atol=4e-6)
        self.assertEqual(points.shape, (160000, 3))
        self.assertAlmostEqual(float(points[:, 0].min()), -9.975, places=5)
        self.assertEqual(conversion['xy_scale'], 1.)
        self.assertEqual(conversion['z_scale'], 1.)

    def test_incomplete_height_not_silently_filled(self):
        tensor = np.zeros((100, 100, 4))
        tensor[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            heightfield_crop(dict(tensor=tensor, bounds=(-20., 20., -20., 20.), resolution=.4))


if __name__ == '__main__':
    unittest.main()
