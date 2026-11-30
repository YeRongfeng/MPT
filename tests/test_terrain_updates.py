"""UGV map updates: world coordinates, overlap, missing data and timestamps."""

import unittest

import numpy as np

from deployment.maps import TERRAIN_LAYERS, TerrainMap
from deployment.terrain_updates import TerrainMapAccumulator


def patch(x=100.1, y=-29.9, width=3, height=2, value=1, stamp=10, resolution=0.2, frame="map"):
    zeros = np.zeros((height, width), dtype=np.float32)
    return TerrainMap({"elevation": zeros + value, "normal_x": zeros.copy(),
                       "normal_y": zeros.copy(), "normal_z": zeros + 1,
                       "obstacle_mask": zeros.copy()},
                      x + np.arange(width) * resolution, y + np.arange(height) * resolution,
                      frame, stamp, resolution)


class TerrainUpdateTests(unittest.TestCase):
    def test_overlap_changes_only_covered_cells(self):
        maps = TerrainMapAccumulator()
        maps.merge(patch(width=5, height=4))
        maps.merge(patch(x=100.3, y=-29.7, width=2, height=2, value=7, stamp=11))
        expected = np.ones((4, 5), np.float32)
        expected[1:3, 1:3] = 7
        np.testing.assert_array_equal(maps.terrain.layers["elevation"], expected)
        np.testing.assert_allclose(maps.terrain.x, 100.1 + np.arange(5) * 0.2)

    def test_expansion_preserves_world_cells_and_unknown_gaps(self):
        maps = TerrainMapAccumulator()
        maps.merge(patch(width=2, height=2))
        maps.merge(patch(x=99.7, y=-30.3, width=1, height=1, value=2, stamp=11))
        maps.merge(patch(x=100.9, y=-29.1, width=1, height=1, value=3, stamp=12))
        result = maps.terrain
        self.assertEqual(result.layers["elevation"].shape, (7, 7))
        np.testing.assert_allclose(result.x[[0, -1]], [99.7, 100.9])
        np.testing.assert_allclose(result.y[[0, -1]], [-30.3, -29.1])
        np.testing.assert_array_equal(result.layers["elevation"][2:4, 2:4], np.ones((2, 2)))
        self.assertEqual(result.layers["elevation"][0, 0], 2)
        self.assertEqual(result.layers["elevation"][-1, -1], 3)
        for name in TERRAIN_LAYERS:
            self.assertTrue(np.isnan(result.layers[name][1, 1]))

    def test_mask_distinguishes_no_change_from_explicit_unknown_and_clear(self):
        maps = TerrainMapAccumulator()
        first = patch()
        first.layers["obstacle_mask"][:] = 1
        maps.merge(first)
        update = patch(stamp=11, value=5)
        update.layers["update_mask"] = np.array([[0, 1, 0], [1, 0, 0]], np.float32)
        for name in TERRAIN_LAYERS:
            update.layers[name][0, 1] = np.nan
        maps.merge(update)
        self.assertTrue(np.isnan(maps.terrain.layers["elevation"][0, 1]))
        self.assertEqual(maps.terrain.layers["obstacle_mask"][1, 0], 0)
        self.assertEqual(maps.terrain.layers["obstacle_mask"][0, 0], 1)
        self.assertEqual(maps.terrain.layers["elevation"][0, 0], 1)

    def test_delayed_full_snapshot_cannot_overwrite_newer_cells(self):
        maps = TerrainMapAccumulator()
        maps.merge(patch(width=1, height=1, stamp=20, value=20))
        maps.merge(patch(width=3, height=2, stamp=10, value=10))
        expected = np.full((2, 3), 10, np.float32)
        expected[0, 0] = 20
        np.testing.assert_array_equal(maps.terrain.layers["elevation"], expected)
        self.assertEqual(maps.terrain.stamp, 20)
        self.assertEqual(maps.merge(patch(width=1, height=1, stamp=19, value=19)), 0)
        maps.merge(patch(width=3, height=2, stamp=10, value=10))
        np.testing.assert_array_equal(maps.terrain.layers["elevation"], expected)

    def test_reject_inconsistent_geometry_without_damaging_current_map(self):
        maps = TerrainMapAccumulator()
        maps.merge(patch())
        before = maps.snapshot()
        for update in (patch(frame="odom"), patch(resolution=0.1), patch(x=100.15)):
            with self.assertRaises(ValueError):
                maps.merge(update)
        np.testing.assert_array_equal(maps.terrain.layers["elevation"], before.layers["elevation"])

    def test_single_cell_unknown_crop_and_reset_to_new_map(self):
        maps = TerrainMapAccumulator()
        maps.merge(patch(width=1, height=1))
        normals, mask = maps.terrain.crop([100.1, -29.9])
        self.assertTrue(np.isfinite(normals).all())
        self.assertEqual(np.count_nonzero(mask), 0)
        maps.reset()
        self.assertIsNone(maps.snapshot())
        maps.merge(patch(frame="new_map", resolution=0.1))
        self.assertEqual(maps.terrain.frame_id, "new_map")

    def test_snapshot_is_independent_of_subsequent_updates(self):
        maps = TerrainMapAccumulator()
        maps.merge(patch())
        snapshot = maps.snapshot()
        maps.merge(patch(value=7, stamp=11))
        np.testing.assert_array_equal(snapshot.layers["elevation"], np.ones((2, 3)))

    def test_timestamp_required_and_empty_mask_does_not_initialize_map(self):
        maps = TerrainMapAccumulator()
        for stamp in (0, -1, np.nan):
            with self.assertRaisesRegex(ValueError, "timestamp"):
                maps.merge(patch(stamp=stamp))
        empty = patch()
        empty.layers["update_mask"] = np.zeros((2, 3), np.float32)
        self.assertEqual(maps.merge(empty), 0)
        self.assertIsNone(maps.snapshot())


if __name__ == "__main__":
    unittest.main()
