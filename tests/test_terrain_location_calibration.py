import unittest

import numpy as np
import torch
from scipy.interpolate import BSpline

from path_meanflow.models.terrain_encoder import CalibratedLocationHead, TerrainLocationHead


class TestTerrainLocationCalibration(unittest.TestCase):
    def setUp(self):
        knots = np.r_[np.zeros(3), np.linspace(0, 1, 24), np.ones(3)]
        spline = BSpline(knots, np.eye(26), 3)
        torch.manual_seed(235)
        self.original = TerrainLocationHead(spline)
        self.calibrated = CalibratedLocationHead(spline)
        torch.nn.init.normal_(self.original.score[-1].weight, std=.3)
        self.calibrated.load_state_dict(self.original.state_dict(), strict=False)
        torch.nn.init.constant_(self.calibrated.read_gain[-1].bias, 1.)
        x = torch.linspace(-3., 3., 26)
        self.controls = torch.stack((x, torch.zeros_like(x)), dim=-1)[None]
        self.image = torch.zeros(1, 4, 120, 120)
        self.image[:, 2:] = 1.

    def test_unknown_or_steep_terrain_preserves_the_original_shift(self):
        unknown = self.image.clone()
        unknown[:, 3, 59, 60] = 0.
        steep = self.image.clone()
        steep[:, 0] = 1.
        for image in (unknown, steep):
            self.assertFalse(self.calibrated.route_is_visible_and_stable(image, self.controls).item())
            torch.testing.assert_close(self.calibrated(image, self.controls),
                                       self.original(image, self.controls), rtol=0, atol=0)

    def test_flat_known_route_enables_differentiable_calibration(self):
        self.assertTrue(self.calibrated.route_is_visible_and_stable(self.image, self.controls).item())
        candidate = self.calibrated(self.image, self.controls)
        delta = self.original(self.image, self.controls) - self.controls
        expected = self.controls + (2 * torch.sigmoid(torch.tensor(1.))) * delta
        torch.testing.assert_close(candidate, expected, rtol=1e-5, atol=2e-6)
        candidate.square().sum().backward()
        grad = self.calibrated.read_gain[-1].bias.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
