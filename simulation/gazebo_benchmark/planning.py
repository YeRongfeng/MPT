"""Controller-independent reference paths and scene qualification."""

from heapq import heappop, heappush
from itertools import product
from math import hypot

import numpy as np
from scipy.ndimage import distance_transform_edt


def straight_reference(start, goal, count=200):
    xy = np.linspace(start[:2], goal[:2], count)
    angle = np.arctan2(*(np.asarray(goal[:2]) - start[:2])[::-1])
    path = np.column_stack([xy, np.full(count, angle)])
    path[0], path[-1] = start, goal
    return path


def astar_reference(scene, start, goal, clearance=0.40):
    """Shortest 8-connected path on the surveyed binary map with a fixed radius."""
    free = scene.observed & ~scene.obstacle_mask
    radius = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * scene.grid.resolution
    free &= radius > clearance + 1e-8
    first, last = (tuple(int(i) for i in scene.grid.indices(pose[:2])) for pose in (start, goal))
    if not (free[first] and free[last]):
        raise ValueError("The 2D A* endpoints lack observed clearance")
    queue = [(hypot(first[0]-last[0], first[1]-last[1]), 0., first)]
    best = {first: 0.}
    predecessor = {}
    steps = [(r, c, hypot(r, c)) for r, c in product((-1, 0, 1), repeat=2) if r or c]
    while queue:
        _, length, here = heappop(queue)
        if here == last:
            break
        if length > best[here]:
            continue
        r, c = here
        for dr, dc, cost in steps:
            nxt = r + dr, c + dc
            if (not scene.grid.contains_indices(*nxt) or not free[nxt]
                    or not (free[r+dr, c] and free[r, c+dc])):
                continue
            candidate = length + cost
            if candidate < best.get(nxt, np.inf):
                best[nxt] = candidate
                predecessor[nxt] = here
                heappush(queue, (candidate + hypot(nxt[0]-last[0], nxt[1]-last[1]), candidate, nxt))
    else:
        raise ValueError("No connected 2D A* reference")
    cells = [last]
    while cells[-1] != first:
        cells.append(predecessor[cells[-1]])
    rows, cols = np.array(cells[::-1]).T
    xy = scene.grid.centers[rows, cols].copy()
    xy[0], xy[-1] = start[:2], goal[:2]
    vec = np.gradient(xy, axis=0)
    path = np.column_stack([xy, np.arctan2(vec[:, 1], vec[:, 0])])
    path[0], path[-1] = start, goal
    return path


def reference_audit(path, grid, obstacles):
    """Audit direct physical intersections and terrain steepness in the fixed grid."""
    from baselines.common import resample_se2

    dense = resample_se2(path, 1001)
    rows, cols = grid.indices(dense[:, :2])
    valid = grid.contains_indices(rows, cols)
    slopes = np.degrees(np.arccos(np.clip(grid.normals[rows[valid], cols[valid], 2], -1, 1)))
    distances = {s.name: float(s.signed_distance(dense[:, :2]).min()) for s in obstacles}
    return {"in_bounds": bool(valid.all()), "max_ground_slope_deg": float(slopes.max()),
            "fraction_ground_slope_gt32": float(np.mean(slopes > 32)),
            "minimum_centerline_clearance_m": min(distances.values(), default=None),
            "centerline_solid_penetrations_m": {name: -d for name, d in distances.items() if d < 0}}
