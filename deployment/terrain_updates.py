"""Merge georeferenced terrain patches on the UGV; no fitting or model code."""

import numpy as np

from deployment.maps import TERRAIN_LAYERS, TerrainMap


class TerrainMapAccumulator:
    """Keep a world-aligned grid and the latest measurement time of each cell.

    Each patch replaces its covered cells, including NaNs (explicitly unknown).
    An optional update_mask layer limits replacement to cells greater than 0.5.
    Uncovered cells retain their data. Newly exposed gaps start as unknown.
    """

    def __init__(self):
        self.terrain = None
        self.cell_stamps = None
        self.revision = 0

    def reset(self):
        self.terrain = None
        self.cell_stamps = None
        self.revision += 1

    def merge(self, patch):
        if not np.isfinite(patch.stamp) or patch.stamp <= 0:
            raise ValueError("Terrain updates need a positive measurement timestamp")
        shape = (len(patch.y), len(patch.x))
        update = np.asarray(patch.layers.get("update_mask", np.ones(shape))) > 0.5
        if update.shape != shape:
            raise ValueError("update_mask has a different patch shape")
        if not np.any(update):
            return 0
        old = self.terrain
        resolution = patch.resolution
        if old is None:
            x0 = y0 = 0
        else:
            if patch.frame_id != old.frame_id:
                raise ValueError("Patch frame differs from the current map; reset before changing frames")
            if not np.isclose(resolution, old.resolution, rtol=1e-6, atol=1e-8):
                raise ValueError("Patch resolution differs from the current map")
            offset = np.array([patch.x[0] - old.x[0], patch.y[0] - old.y[0]]) / old.resolution
            if not np.allclose(offset, np.rint(offset), rtol=0, atol=1e-5):
                raise ValueError("Patch cells do not align with the current world grid")
            x0, y0 = np.rint(offset).astype(int)

        old_width, old_height = (len(old.x), len(old.y)) if old is not None else (0, 0)
        left, bottom = min(0, x0), min(0, y0)
        right, top = max(old_width, x0 + shape[1]), max(old_height, y0 + shape[0])
        expanded = old is None or (left, bottom, right, top) != (0, 0, old_width, old_height)
        if expanded:
            new_shape = (top - bottom, right - left)
            layers = {name: np.full(new_shape, np.nan, dtype=np.float32) for name in TERRAIN_LAYERS}
            stamps = np.full(new_shape, -np.inf, dtype=np.float64)
            if old is not None:
                previous = np.s_[-bottom:old_height - bottom, -left:old_width - left]
                for name in TERRAIN_LAYERS:
                    layers[name][previous] = old.layers[name]
                stamps[previous] = self.cell_stamps
            origin_x, origin_y = (old.x[0], old.y[0]) if old is not None else (patch.x[0], patch.y[0])
            self.terrain = TerrainMap(
                layers, origin_x + (np.arange(new_shape[1]) + left) * resolution,
                origin_y + (np.arange(new_shape[0]) + bottom) * resolution,
                patch.frame_id, old.stamp if old is not None else 0, resolution,
            )
            self.cell_stamps = stamps

        region = np.s_[y0 - bottom:y0 - bottom + shape[0], x0 - left:x0 - left + shape[1]]
        timestamps = self.cell_stamps[region]
        accept = update & (patch.stamp >= timestamps)
        count = int(np.count_nonzero(accept))
        for name in TERRAIN_LAYERS:
            self.terrain.layers[name][region][accept] = np.asarray(patch.layers[name])[accept]
        timestamps[accept] = patch.stamp
        if count:
            self.terrain.stamp = max(self.terrain.stamp, patch.stamp)
        if count or expanded:
            self.revision += 1
        return count

    def snapshot(self):
        if self.terrain is None:
            return None
        terrain = self.terrain
        return TerrainMap({name: value.copy() for name, value in terrain.layers.items()},
                          terrain.x.copy(), terrain.y.copy(), terrain.frame_id,
                          terrain.stamp, terrain.resolution)
