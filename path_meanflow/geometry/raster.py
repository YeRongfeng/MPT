"""Raster cells and continuous polyline crossings in a metric grid."""

import numpy as np


def path_pixels(points, shape, bounds, resolution):
    cols = np.floor((points[:, 0] - bounds[0]) / resolution).astype(int)
    rows = np.floor((points[:, 1] - bounds[2]) / resolution).astype(int)
    return np.clip(rows, 0, shape[0] - 1), np.clip(cols, 0, shape[1] - 1)


def polyline_cells(polyline, shape, bounds, resolution):
    """Include every grid cell crossed by a continuous piecewise-linear path."""
    points = np.asarray(polyline, dtype=np.float64)[:, :2]
    xy = (points - [bounds[0], bounds[2]]) / resolution
    # Check both sides of every raster-edge crossing, plus the vertices.
    cell_xy = [np.floor(xy).astype(np.intp)]
    lo = np.minimum(xy[:-1], xy[1:])
    hi = np.maximum(xy[:-1], xy[1:])
    for axis in (0, 1):
        first = np.floor(lo[:, axis]).astype(np.intp) + 1
        count = np.maximum(0, np.ceil(hi[:, axis]).astype(np.intp) - first)
        indices = np.repeat(np.arange(len(count)), count)
        if not len(indices):
            continue
        edges = first[indices] + np.arange(len(indices)) - np.repeat(np.cumsum(count) - count, count)
        start = xy[indices]
        delta = xy[indices + 1] - start
        time = (edges - start[:, axis]) / delta[:, axis]
        cell_xy.extend(np.floor(start + (time + eps)[:, None] * delta).astype(np.intp)
                       for eps in (-1e-8, 0.0, 1e-8))
    cols, rows = np.concatenate(cell_xy).T
    valid = ((points >= [bounds[0], bounds[2]]) &
             (points <= [bounds[1], bounds[3]])).all()
    return (np.clip(rows, 0, shape[0] - 1), np.clip(cols, 0, shape[1] - 1)), bool(valid)


def crossed_cells_ok(points, free, grid):
    pixels, within = polyline_cells(points, free.shape, grid.bounds, grid.resolution)
    return bool(within and free[pixels].all())


def traversed_segments(points, free, grid):
    """Localize crossings using the same cell traversal as the frozen evaluator."""
    if crossed_cells_ok(points, free, grid):
        return np.ones(len(points) - 1, dtype=bool)
    indices = np.floor((points - [grid.bounds[0], grid.bounds[2]]) / grid.resolution).astype(int)
    inside = ((indices >= 0) & (indices < grid.grid_size)).all(axis=-1)
    cols, rows = indices.clip(0, grid.grid_size - 1).T
    good = inside & free[rows, cols]
    same = (indices[1:] == indices[:-1]).all(axis=-1)
    segments = good[:-1] & good[1:]
    for i in np.flatnonzero(segments & ~same):
        segments[i] = crossed_cells_ok(points[i:i+2], free, grid)
    return segments
