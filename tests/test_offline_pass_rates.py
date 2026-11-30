import unittest

from simulation.offline_pass_rates import curvature_pass, summarize_pass_rates


class OfflinePassRatesTest(unittest.TestCase):
    def test_relaxed_curvature_preserves_other_constraints_and_denominators(self):
        records = []
        for env, source, kappa, forbidden, found in (
            ('a', 0, 1.8, True, True), ('a', 1, 1.6, True, True),
            ('b', 0, 2.1, True, True), ('b', 1, 2.3, True, True),
            ('c', 0, 1.5, False, True), ('c', 1, None, False, False),
        ):
            records.append(dict(environment=env, path_id=0, source_index=source,
                max_curvature=kappa, forbidden_region_ok=forbidden, found=found,
                finite_ok=found, stability_ok=True, endpoint_yaw_ok=True))
        m = summarize_pass_rates(records)
        self.assertEqual(m['trajectory_count'], 6)
        self.assertEqual(m['conditions'], 3)
        self.assertEqual(m['found_count'], 5)
        self.assertEqual(m['curvature_ok_count_1p6'], 2)
        self.assertEqual(m['curvature_ok_count_2p1'], 4)
        self.assertEqual(m['joint_ok_count_1p6'], 1)
        self.assertEqual(m['joint_ok_count_2p1'], 3)
        self.assertEqual(m['safe_at_1_1p6'], 0.)
        self.assertAlmostEqual(m['safe_at_1_2p1'], 2/3)
        self.assertEqual(m['safe_at_k_count_1p6'], 1)
        self.assertEqual(m['safe_at_k_count_2p1'], 2)
        self.assertAlmostEqual(m['safe_at_k_1p6'], 1/3)
        self.assertAlmostEqual(m['safe_at_k_2p1'], 2/3)

    def test_curvature_boundary_tolerance_and_nonfinite(self):
        self.assertEqual(curvature_pass([2.1, 2.1+3e-6, None, float('inf')], 2.1).tolist(),
                         [True, False, False, False])

    def test_first_source_is_required(self):
        row = dict(environment='a', path_id=0, source_index=1, found=True,
                   finite_ok=True, forbidden_region_ok=True, stability_ok=True,
                   endpoint_yaw_ok=True, max_curvature=1.)
        with self.assertRaisesRegex(ValueError, 'source_index0'):
            summarize_pass_rates([row])


if __name__ == '__main__':
    unittest.main()
