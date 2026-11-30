import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.interpolate import BSpline, make_interp_spline
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG, STABILITY_MAP_FILENAME
from bspline_utils import cubic_curvature_extrema

from boundary_constrained_path import BoundaryConstrainedPathRepresentation
from geometry.constrained_training import (
    ConstrainedTargetCache, RejectedTarget, collate_admitted_targets, fitting_matrices, rejection_reasons,
)
from geometry.constrained_fit import fit_constrained_path


class ConstrainedTrainingTest(unittest.TestCase):
    def test_feasible_curvature_still_triggers_fit_for_low_stability(self):
        x = np.linspace(-2., 2., 101)
        path = np.column_stack((x, np.zeros_like(x), np.zeros_like(x))).astype(np.float32)
        coordinates = MAP_CONFIG.bounds[0] + (np.arange(MAP_CONFIG.grid_size) + .5) * MAP_CONFIG.resolution
        clearance = .135 + coordinates[:, None] + .0125 * coordinates[None, :]**2
        field = torch.from_numpy(clearance.astype(np.float32)).unsqueeze(-1).expand(-1, -1, MAP_CONFIG.yaw_bins)
        rep = BoundaryConstrainedPathRepresentation()
        limit = SAFETY_COST_CONFIG.curvature_limit
        with tempfile.TemporaryDirectory() as directory:
            args = (path, Path(directory), rep, fitting_matrices(), limit)
            safe = fit_constrained_path(*args, cost_map=torch.ones_like(field))
            repaired = fit_constrained_path(*args, cost_map=field)
        self.assertFalse(safe['optimization_rounds'])
        self.assertLess(repaired['baseline_max_curvature'], limit)
        self.assertLess(repaired['original_saved_point_stability_margin_min_m'], SAFETY_COST_CONFIG.d_safe_meters)
        self.assertTrue(repaired['optimization_rounds'])
        self.assertTrue(repaired['legacy_stability_ok'])
        self.assertTrue(repaired['curvature_ok'])
        self.assertLess(repaired['position_rmse_m'], .05)

    def test_continuous_curvature_includes_peak_between_10001_uniform_samples(self):
        a, peak = 1 / 3, 1.60003
        knots = np.r_[[0.] * 4, a, [1.] * 4]
        u = np.array([0., .15, a, .70, 1.])
        y = peak * ((u-a)**2 / 2 - np.abs(u-a)**3 / 6)
        curve = make_interp_spline(u, np.c_[u, y], t=knots, k=3)
        sample_u = np.linspace(0., 1., 10001)
        v, acc = curve.derivative()(sample_u), curve.derivative(2)(sample_u)
        sampled = np.abs(v[:, 0]*acc[:, 1]-v[:, 1]*acc[:, 0]) / np.linalg.norm(v, axis=1)**3
        self.assertLess(sampled.max(), 1.6)
        places, k = cubic_curvature_extrema(curve.c, knots)
        self.assertAlmostEqual(places[k.argmax()], a, places=12)
        self.assertAlmostEqual(k.max(), peak, places=10)

    def test_continuous_curvature_finds_interior_peak_and_zero_tangent(self):
        a, b = .382, 2.7
        first = np.array([0., b*a*a]); last = np.array([1., b*(1-a)**2])
        controls = np.array([first, first + np.array([1., -2*b*a])/3,
                             last - np.array([1., 2*b*(1-a)])/3, last])
        knots = np.r_[[0.] * 4, [1.] * 4]
        u, k = cubic_curvature_extrema(controls, knots)
        self.assertAlmostEqual(u[k.argmax()], a, places=10)
        self.assertAlmostEqual(k.max(), 2*b, places=10)
        folded = BSpline(knots, np.c_[[.25, -1/12, -1/12, .25], np.zeros(4)], 3)
        u, k = cubic_curvature_extrema(folded.c, knots)
        self.assertTrue(np.isinf(k[np.isclose(u, .5)]).any())

    def test_optional_diagnostics_skip_rejected_targets(self):
        from posterior_pipeline import (mask_leakage_diagnostics,
            mask_generation_diagnostics, noise_invariance_diagnostics)
        class RejectedDataset:
            def __len__(self): return 2
            def __getitem__(self, index): return RejectedTarget(index, ('curvature',))
            def get_item(self, index, **kwargs): return self[index]
        data = RejectedDataset()
        self.assertEqual(mask_leakage_diagnostics(data)['samples'], 0)
        self.assertEqual(mask_generation_diagnostics(data)['samples'], 0)
        model = torch.nn.Linear(1, 1)
        self.assertTrue(model.training)
        result = noise_invariance_diagnostics(model, data, 'cpu', max_contexts=2, noise_draws=2)
        self.assertEqual(result['contexts'], 0)
        self.assertTrue(model.training)

    def test_collation_keeps_only_admitted_indices_and_reports_empty_batch(self):
        a = dict(index=torch.tensor(3))
        b = dict(index=torch.tensor(9))
        bad = RejectedTarget(5, ('curvature', 'stability'))
        batch = collate_admitted_targets([a, bad, b])
        self.assertEqual(batch['index'].tolist(), [3, 9])
        self.assertEqual(batch['_target_admission']['rejected'], 1)
        empty = collate_admitted_targets([bad, bad])
        self.assertNotIn('index', empty)
        self.assertEqual(empty['_target_admission']['used'], 0)
        self.assertEqual(empty['_target_admission']['reasons']['curvature'], 2)

    def test_disk_cache_reuses_fits_and_changed_sources_invalidate(self):
        with tempfile.TemporaryDirectory(prefix='mpt-constrained-cache-') as tmp:
            root = Path(tmp)
            env = root/'env000000'
            env.mkdir()
            for filename in ('path_0.p', 'map.p', STABILITY_MAP_FILENAME):
                (env/filename).touch()
            path = np.c_[np.linspace(-1, 1, 100), np.ones(100), np.zeros(100)].astype(np.float32)
            map_data = dict(bounds=(-10, 10, -10, 10), resolution=.2,
                            valid_mask=np.ones((100, 100), bool))
            cost = torch.ones((100, 100, 36))
            rep = BoundaryConstrainedPathRepresentation()
            def solve(*args, visualization, **kwargs):
                self.assertTrue(torch.is_grad_enabled())
                visualization['candidate_state'] = np.zeros((22, 2), np.float32)
                return dict(seconds=0., optimization_rounds=[])
            with patch('geometry.constrained_training.fit_constrained_path', side_effect=solve) as fit:
                cache = ConstrainedTargetCache(root/'cache')
                with torch.no_grad():
                    state, metrics = cache.get(env/'path_0.p', path, map_data, cost, rep)
                self.assertEqual(state.shape, (22, 2))
                self.assertFalse(rejection_reasons(metrics))
                metrics = {**metrics, 'position_rmse_m': .06}
                self.assertIn('position_rmse_m', rejection_reasons(metrics))
                self.assertNotIn('position_rmse_m', rejection_reasons(metrics,
                    dict(position_rmse_m=.07, position_max_deviation_m=.15)))
                disk_cache = ConstrainedTargetCache(root/'cache')
                disk_cache.get(env/'path_0.p', path, map_data, cost, rep)
                self.assertEqual(fit.call_count, 1)
                stat = (env/'path_0.p').stat()
                os.utime(env/'path_0.p', ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
                disk_cache.get(env/'path_0.p', path, map_data, cost, rep)
                self.assertEqual(fit.call_count, 2)


if __name__ == '__main__':
    unittest.main()
