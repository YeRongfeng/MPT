"""UAV coverage, terrain viewshed and whole-object obstacle sampling."""
from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

from path_meanflow.geometry.raster import path_pixels, polyline_cells
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle


SURVEY_SEMANTICS = "coverage_viewshed_pcseg"


def _configuration_connected(mask, path, bounds, resolution, vehicle_radius_m):
    from scipy.ndimage import label

    configuration = erode_mask_for_vehicle(
        mask, vehicle_radius_meters=vehicle_radius_m, resolution=resolution,
    )
    components, _ = label(configuration > 0.5, structure=np.ones((3, 3), dtype=int))
    rows, cols = path_pixels(path[[0, -1], :2], mask.shape, bounds, resolution)
    first, last = components[rows, cols]
    return bool(first != 0 and first == last)


def _grid_centers(
    shape: Tuple[int, int],
    bounds: Tuple[float, float, float, float],
    resolution: float,
) -> Tuple[np.ndarray, np.ndarray]:
    height, width = shape
    xmin, _, ymin, _ = bounds
    cols = np.arange(width, dtype=np.float32)
    rows = np.arange(height, dtype=np.float32)
    grid_x = xmin + (cols[None, :] + 0.5) * float(resolution)
    grid_y = ymin + (rows[:, None] + 0.5) * float(resolution)
    return np.broadcast_to(grid_x, (height, width)), np.broadcast_to(grid_y, (height, width))


def _resample_path(path_xy: np.ndarray, spacing_m: float) -> np.ndarray:
    path = np.asarray(path_xy, dtype=np.float32)[..., :2]
    segment = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    if cumulative[-1] <= 1e-6:
        return path[:1].copy()
    distances = np.arange(0.0, cumulative[-1] + 0.5 * spacing_m, spacing_m)
    distances = np.clip(distances, 0.0, cumulative[-1])
    if distances[-1] < cumulative[-1]:
        distances = np.append(distances, cumulative[-1])
    return np.stack(
        [np.interp(distances, cumulative, path[:, axis]) for axis in range(2)],
        axis=1,
    ).astype(np.float32)



def _survey_coverage_route(mode, bounds, endpoints, rng):
    """Sample standard coverage lines independently of the ground route."""
    xmin, xmax, ymin, ymax = bounds
    center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    half = np.array([xmax - xmin, ymax - ymin]) / 2
    if mode == "boustrophedon":
        width = np.linspace(-1, 1, max(2, int(np.ceil(2 * half[1] / 2.5)) + 1))
        ends = np.ones(len(width))
        ends[1::2] = -1
        route = np.stack([np.column_stack([-ends, width]),
                          np.column_stack([ends, width])], axis=1).reshape(-1, 2)
        if rng.integers(2):
            route = route[:, ::-1]
        route *= rng.choice([-1, 1], size=2)
        route = center + route * half
    elif mode == "spiral":
        turns = max(2, int(np.ceil(max(half) / 2.5)))
        theta = np.linspace(0, 2 * np.pi * turns, turns * 50 + 1)
        angle = rng.uniform(0, 2 * np.pi) + rng.choice([-1, 1]) * theta
        direction = np.column_stack([np.cos(angle), np.sin(angle)])
        square = direction / np.maximum(np.abs(direction).max(axis=1, keepdims=True), 1e-8)
        route = center + half * (theta / theta[-1])[:, None] * square
        if rng.integers(2):
            route = route[::-1]
    else:
        start, goal = endpoints[:, :2]
        direction = goal - start
        direction /= max(np.linalg.norm(direction), 1e-6)
        normal = np.array([-direction[1], direction[0]])
        offset = rng.choice([-1, 1]) * rng.uniform(2.1, 3.2) * normal
        before, after = start - 1.5 * direction, goal + 1.5 * direction
        route = np.stack([before, after, after + offset, before + offset,
                          before - offset, after - offset])
        route = np.clip(route, [xmin, ymin], [xmax, ymax])
    return _resample_path(route, 1.65)


@lru_cache(maxsize=16)
def _survey_disk_and_rays(radius_m, resolution, width):
    radius = int(np.ceil(radius_m / resolution))
    row, col = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    keep = (row**2 + col**2) * resolution**2 <= radius_m**2
    offsets = np.column_stack([row[keep], col[keep]])
    distance = np.abs(offsets).max(axis=1)
    step = np.arange(1, radius)[None, :]
    inside = step < distance[:, None]
    fractions = step / np.maximum(1, distance[:, None])
    ray = np.rint(offsets[:, None, :] * fractions[..., None]).astype(np.intp)
    flat_ray = ray[..., 0] * width + ray[..., 1]
    flat_ray[~inside] = 0
    return offsets, flat_ray, fractions.astype(np.float32), inside


def _survey_scan(observed, terrain, row, col, offsets, rays, fractions, ray_interior):
    """Accumulate newly observed cells from one UAV pose."""
    rows, cols = (offsets + (row, col)).T
    ids = np.flatnonzero((rows >= 0) & (rows < observed.shape[0]) &
                         (cols >= 0) & (cols < observed.shape[1]))
    ids = ids[~observed[rows[ids], cols[ids]]]
    if terrain is not None and len(ids):
        target = terrain[rows[ids], cols[ids]]
        scanner_height = terrain[row, col] + 5.0
        ray_z = terrain.ravel()[row * terrain.shape[1] + col + rays[ids]]
        ray_height = scanner_height + (target[:, None] - scanner_height) * fractions[ids]
        blocked = (ray_z > ray_height + 0.03) & ray_interior[ids]
        ids = ids[~blocked.any(axis=1)]
    observed[rows[ids], cols[ids]] = True


def _survey_required_observed(observed, pixels, closing):
    missing = np.flatnonzero(~observed[pixels])
    if not len(missing):
        return True
    if closing is None:
        return False
    rows, cols = (axis[missing] for axis in pixels)
    height, width = observed.shape
    if np.any((rows == 0) | (rows == height - 1) | (cols == 0) | (cols == width - 1)):
        return False
    # A 3x3 closing cannot fill a cell with no input within its 5x5
    # neighborhood. Check a few of the missing cells before closing the grid.
    step = max(1, len(missing) // 4)
    for row, col in zip(rows[::step], cols[::step]):
        if not observed[max(0, row - 2):row + 3, max(0, col - 2):col + 3].any():
            return False
    return bool(closing(observed)[rows, cols].all())


def _survey_place_extra_obstacles(free, support, terrain, required, trajectory, endpoints, headings,
                              rng, bounds, resolution, vehicle_radius_m, *,
                              candidate_centers=None, target_count=None, check_configuration=False):
    from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label

    shape = free.shape
    extra = np.zeros_like(free)
    endpoint_pixels = path_pixels(endpoints[:, :2], shape, bounds, resolution)
    neighborhood = np.ones((3, 3), dtype=bool)
    traversable = free & support
    configuration = None
    if candidate_centers is not None or check_configuration:
        configuration = erode_mask_for_vehicle(
            free, vehicle_radius_meters=vehicle_radius_m, resolution=resolution,
        ).astype(bool) & support

    def preserves_configuration(extra):
        remaining = erode_mask_for_vehicle(
            free & ~extra, vehicle_radius_meters=vehicle_radius_m, resolution=resolution,
        ).astype(bool) & support
        components, _ = label(remaining, structure=neighborhood)
        first, last = components[endpoint_pixels]
        return bool(first and first == last and remaining[required & configuration].all())

    gentle = None
    if terrain is not None:
        dy, dx = np.gradient(terrain, resolution)
        gentle = np.hypot(dx, dy) <= np.tan(np.deg2rad(32.0))

    def connected(area, kernel):
        components, _ = label(binary_erosion(area, structure=kernel), structure=neighborhood)
        first, last = components[endpoint_pixels]
        return bool(first and first == last)

    # Keep the widest gentle route present before placement. If no gentle
    # route meets even the smallest width, preserve the widest geometric one.
    widths = (0.50, 0.40, 0.30, 0.20)
    extent = int(np.ceil(max(widths) / resolution))
    yy, xx = np.mgrid[-extent:extent + 1, -extent:extent + 1] * resolution
    distance = np.hypot(xx, yy)
    kernels = [distance <= radius + 1e-9 for radius in widths]
    levels = [(traversable, False)] if gentle is None else [
        (traversable & gentle, True), (traversable, False),
    ]
    level = next(((area, check_gentle, radius, kernel)
                  for area, check_gentle in levels
                  for radius, kernel in zip(widths, kernels) if connected(area, kernel)), None)
    if level is None and candidate_centers is None:
        return extra, 0, None, False
    if candidate_centers is None:
        corridor, check_gentle, corridor_radius, kernel = level
    else:
        corridor_radius, check_gentle = vehicle_radius_m, False

    grid_x, grid_y = _grid_centers(shape, bounds, resolution)
    extra_endpoint_guard = np.zeros_like(free)
    for pose, heading, back, forward in zip(endpoints, headings, (0., 2.2), (2.4, 1.8)):
        x, y = grid_x - pose[0], grid_y - pose[1]
        along = x * heading[0] + y * heading[1]
        across = y * heading[0] - x * heading[1]
        extra_endpoint_guard |= ((np.hypot(x, y) <= 1.8) |
                                 ((along >= -back) & (along <= forward) & (np.abs(across) <= .6)))
    placeable = traversable & ~extra_endpoint_guard
    available = np.argwhere(placeable)
    if not len(available):
        return extra, 0, corridor_radius, check_gentle

    if trajectory is not None:
        target = int(rng.integers(3, 10))
        path = trajectory[:, :2]
        segments = np.diff(path, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        arc = np.r_[0, np.cumsum(lengths)]
        # The path and obstacle can each reach half a cell diagonal away
        # from their raster centers. Budget both to certify physical clearance.
        demo_safe = distance_transform_edt(~required, sampling=resolution) >= (
            vehicle_radius_m + .35 + np.sqrt(2) * resolution
        )
    else:
        target = (int(rng.integers(2, 8)) if target_count is None else target_count)
        if candidate_centers is not None:
            target = 1
        chord = endpoints[1, :2] - endpoints[0, :2]
        normal = np.array([-chord[1], chord[0]]) / max(np.linalg.norm(chord), 1e-8)

    # Rasterize the whole shape on a local grid large enough for its clearance.
    clearance_cells = int(np.ceil(vehicle_radius_m / resolution))
    dy, dx = np.mgrid[-clearance_cells:clearance_cells + 1, -clearance_cells:clearance_cells + 1]
    # Adjacent cell squares share an edge or a corner. Reserve the gap
    # between their edges, including the diagonal neighbors at 0.2 m resolution.
    footprint = np.hypot(np.maximum(np.abs(dx) - 1, 0), np.maximum(np.abs(dy) - 1, 0))
    footprint = (footprint * resolution < vehicle_radius_m) | ((dx == 0) & (dy == 0))
    extent = int(np.ceil(.8 / resolution)) + clearance_cells
    yy, xx = np.mgrid[-extent:extent + 1, -extent:extent + 1]
    x, y = xx * resolution, yy * resolution
    distance_sq = x*x + y*y
    margin = 2 * int(np.floor(corridor_radius / resolution + 1e-9)) + 1
    height, width = shape
    placed = 0
    attempts = candidate_centers if candidate_centers is not None else [None] * (target * 12)
    for on_policy_center in attempts:
        if on_policy_center is not None or rng.random() < .6:
            if on_policy_center is not None:
                center = on_policy_center
            elif trajectory is None:
                center = endpoints[0, :2] + rng.uniform(.20, .80) * chord + rng.uniform(-2.8, 2.8) * normal
            elif arc[-1] > 0:
                s = rng.uniform(0, arc[-1])
                i = np.searchsorted(arc, s, side="right") - 1
                tangent = segments[i] / lengths[i]
                offset = rng.uniform(.85, 3.) * rng.choice((-1, 1))
                center = path[i] + (s - arc[i]) * tangent + offset * np.array([-tangent[1], tangent[0]])
            else:
                continue
            col, row = np.floor((center - [bounds[0], bounds[2]]) / resolution).astype(int)
            if not (0 <= row < height and 0 <= col < width and placeable[row, col]):
                continue
            if on_policy_center is not None and not configuration[row, col]:
                continue
            if trajectory is not None and gentle is not None and not gentle[row, col]:
                continue
        else:
            row, col = available[rng.integers(len(available))]

        kind = rng.random()
        if kind < .40:
            angle = rng.uniform(0, 2 * np.pi)
            along = x * np.cos(angle) + y * np.sin(angle)
            across = y * np.cos(angle) - x * np.sin(angle)
            candidate = (np.abs(along) <= rng.uniform(.65, 1.35) / 2) & (
                np.abs(across) <= rng.uniform(.45, .95) / 2
            )
        elif kind < .75:
            candidate = distance_sq <= rng.uniform(.25, .68)**2
        else:
            radius = rng.uniform(.26, .60)
            angle = rng.uniform(0, 2 * np.pi)
            ox, oy = radius * .60 * np.array([np.cos(angle), np.sin(angle)])
            candidate = (distance_sq <= radius**2) | ((x - ox)**2 + (y - oy)**2 <= (radius * .72)**2)

        rr, cc = np.nonzero(binary_dilation(candidate, structure=footprint))
        rr, cc = rr + row - extent, cc + col - extent
        if rr.min() < 0 or rr.max() >= height or cc.min() < 0 or cc.max() >= width:
            continue
        if not placeable[rr, cc].all() or extra[rr, cc].any():
            continue
        rr, cc = row + yy[candidate], col + xx[candidate]
        if configuration is not None and required[rr, cc].any():
            continue
        if trajectory is not None and not demo_safe[rr, cc].all():
            continue

        # A patch clear before placement leaves a connected ring after erosion.
        # Its padding covers both erosion of the ring and dilation of the object.
        r0, r1 = rr.min() - margin, rr.max() + margin + 1
        c0, c1 = cc.min() - margin, cc.max() + margin + 1
        patch = np.s_[r0:r1, c0:c1]
        er, ec = endpoint_pixels
        contains_endpoint = ((er >= r0) & (er < r1) & (ec >= c0) & (ec < c1)).any()
        clear_ring = (on_policy_center is None and r0 >= 0 and c0 >= 0 and r1 <= height and c1 <= width and
                      not contains_endpoint and corridor[patch].all() and not extra[patch].any())
        extra[rr, cc] = True
        preserves_corridor = on_policy_center is not None or clear_ring or connected(corridor & ~extra, kernel)
        if preserves_corridor and (configuration is None or preserves_configuration(extra)):
            placed += 1
            if placed == target:
                break
        else:
            extra[rr, cc] = False
    return extra, placed, corridor_radius, check_gentle


def place_counterfactual_obstacles(free, support, terrain, endpoints, path, rng, *,
                                   bounds, resolution, vehicle_radius_m, endpoint_corridor_m,
                                   extra_clutter_prob):
    """Block a current proposal on the same survey, keeping its endpoints connected."""
    headings = np.column_stack((np.cos(endpoints[:, 2]), np.sin(endpoints[:, 2])))
    required = np.zeros_like(free)
    for pose, heading, sign in zip(endpoints, headings, (1, -1)):
        corridor = np.stack((pose[:2], pose[:2] + sign * endpoint_corridor_m * heading))
        cells, _ = polyline_cells(corridor, free.shape, bounds, resolution)
        required[cells] = True

    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    centers = np.empty((0, 2))
    if np.isfinite(arc[-1]) and arc[-1] > 0:
        samples = rng.uniform(.25, .75, size=12) * arc[-1]
        centers = np.column_stack([np.interp(samples, arc, axis) for axis in path.T])

    extra, placed, _, _ = _survey_place_extra_obstacles(
        free, support, terrain, required, None, endpoints, headings,
        rng, bounds, resolution, vehicle_radius_m, candidate_centers=centers,
    )
    if not placed or rng.random() < extra_clutter_prob:
        clutter, _, _, _ = _survey_place_extra_obstacles(
            free & ~extra, support, terrain, required, None, endpoints, headings,
            rng, bounds, resolution, vehicle_radius_m,
            target_count=int(rng.integers(1, 3)) if placed else None, check_configuration=True,
        )
        extra |= clutter
    return extra, bool(placed)


def generate_survey_layers(
    shape, trajectory_xy=None, seed=0, *, elevation=None, base_obstacle_mask=None,
    bounds=(-10.0, 10.0, -10.0, 10.0), resolution=0.2, p_mask=1.0,
    vehicle_radius_m=0.2, endpoint_corridor_m=0.5, require_trajectory_clear=True,
    extra_obstacles="none", start_pose=None, goal_pose=None,
    configuration_support=None, additional_required_paths=(),
):
    """Return observed cells, visible obstacles and metadata for a UAV survey.

    Independent mode takes endpoint poses explicitly and never touches a
    trajectory argument. Complete mode is the fully surveyed condition.
    """
    from scipy.ndimage import binary_closing, binary_dilation

    expected_mode = "safe_off_route" if require_trajectory_clear else "corridor_dynamic"
    if extra_obstacles not in ("none", expected_mode):
        raise ValueError(f"Extra obstacles must be none or {expected_mode} for this survey")
    enable_extra_obstacles = extra_obstacles != "none"
    rng = np.random.default_rng(int(seed))
    if require_trajectory_clear:
        if trajectory_xy is None:
            raise ValueError("A demonstration is required for Stage 1")
        trajectory = np.asarray(trajectory_xy)
        if start_pose is None:
            start_pose = trajectory[0]
        if goal_pose is None:
            goal_pose = trajectory[-1]
    if start_pose is None or goal_pose is None:
        raise ValueError("Explicit start_pose and goal_pose are required in independent mode")
    endpoints = np.stack([start_pose, goal_pose]).astype(np.float64)
    base = (np.zeros(shape, dtype=bool) if base_obstacle_mask is None else
            np.asarray(base_obstacle_mask) > 0.5)
    support = (np.ones(shape, dtype=bool) if configuration_support is None else
               np.asarray(configuration_support) > 0.5)
    terrain = None if elevation is None else np.ascontiguousarray(elevation, dtype=np.float32)
    if base.shape != tuple(shape) or support.shape != tuple(shape) or (
        terrain is not None and terrain.shape != tuple(shape)
    ):
        raise ValueError("Elevation, obstacles and support must share the observation shape")

    radius_px = int(np.ceil(vehicle_radius_m / resolution))
    dy, dx = np.mgrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    footprint = (dx**2 + dy**2) <= radius_px**2
    direction = endpoints[1, :2] - endpoints[0, :2]
    direction /= max(np.linalg.norm(direction), 1e-8)
    headings = (np.column_stack([np.cos(endpoints[:, 2]), np.sin(endpoints[:, 2])])
                if endpoints.shape[1] >= 3 else np.stack([direction, direction]))
    endpoint_cells = np.zeros(shape, dtype=bool)
    endpoint_in_bounds = True
    for pose, heading, sign in zip(endpoints, headings, [1, -1]):
        corridor = np.stack([pose[:2], pose[:2] + sign * endpoint_corridor_m * heading])
        pixels, in_bounds = polyline_cells(corridor, shape, bounds, resolution)
        endpoint_cells[pixels] = True
        endpoint_in_bounds &= in_bounds
    endpoint_protection = binary_dilation(endpoint_cells, structure=footprint)
    base_unprotected = base & ~endpoint_protection

    required = endpoint_cells.copy()
    required_in_bounds = endpoint_in_bounds
    if require_trajectory_clear:
        for path in (trajectory, *additional_required_paths):
            pixels, in_bounds = polyline_cells(path, shape, bounds, resolution)
            required[pixels] = True
            required_in_bounds &= in_bounds
    required_footprint = binary_dilation(required, structure=footprint)
    required_pixels = np.nonzero(required_footprint)
    demo_conflict = bool(require_trajectory_clear and (required_footprint & base_unprotected).any())
    support_conflict = bool(not required_in_bounds or (required & ~support).any())

    def connected(free):
        # Erosion of vehicle clearance is applied to the raw free raster. The
        # canonical support is a separate vehicle-center constraint.
        if configuration_support is None:
            return _configuration_connected(free, endpoints, bounds, resolution, vehicle_radius_m)
        from scipy.ndimage import label
        configuration = erode_mask_for_vehicle(
            free, vehicle_radius_meters=vehicle_radius_m, resolution=resolution,
        ) > 0.5
        components, _ = label(configuration & support, structure=np.ones((3, 3)))
        first, last = components[path_pixels(endpoints[:, :2], shape, bounds, resolution)]
        return bool(first and first == last)

    modes = ("boustrophedon", "spiral", "forward_recon", "complete")
    mode = str(rng.choice(modes, p=(.35, .25, .25, .15))) if rng.random() < p_mask else "complete"
    proposed = mode
    fallback = False
    observations = endpoint_protection.copy()
    minimum_scans = scans = 0
    attempts = 1
    neighborhood = np.ones((3, 3), dtype=bool)
    closing = None if terrain is None else lambda raster: binary_closing(raster, structure=neighborhood)
    if mode != "complete" and not demo_conflict and not support_conflict:
        offsets, rays, fractions, ray_interior = _survey_disk_and_rays(3.6, resolution, shape[1])
        candidates = (mode,) if mode == "boustrophedon" else (mode, "boustrophedon")
        for attempt, candidate in enumerate(candidates, 1):
            attempts = attempt
            observations = endpoint_protection.copy()
            route = _survey_coverage_route(candidate, bounds, endpoints, rng)
            rows, cols = path_pixels(route, shape, bounds, resolution)
            extra_scans = max(1, int(np.ceil(len(rows) * rng.uniform(.02, .25))))
            allowed_scan_count = len(rows) if require_trajectory_clear else max(
                1, int(np.ceil(len(rows) * rng.uniform(.42, .85)))
            )
            minimum_scans = 0
            for scans, (row, col) in enumerate(zip(rows, cols), 1):
                _survey_scan(observations, terrain, row, col, offsets, rays, fractions, ray_interior)
                if require_trajectory_clear:
                    if not minimum_scans and _survey_required_observed(observations, required_pixels, closing):
                        minimum_scans = scans
                    if minimum_scans and scans >= minimum_scans + extra_scans:
                        break
                elif scans >= allowed_scan_count and connected(observations & ~base_unprotected):
                    minimum_scans = scans
                    break
            if closing is not None:
                observations |= closing(observations)
            free = observations & ~base_unprotected
            if (require_trajectory_clear and np.all(free[required_pixels])) or (
                not require_trajectory_clear and connected(free)
            ):
                mode = candidate
                break
        else:
            fallback = True
    elif mode != "complete":
        fallback = True
    if fallback or mode == "complete":
        observations.fill(True)
        mode = "complete"

    base_observed = base_unprotected & observations
    free = observations & ~base_observed
    is_connected = bool(
        not support_conflict and free[required_pixels].all() and connected(free)
        if not require_trajectory_clear else not support_conflict and connected(free)
    )
    extra = np.zeros(shape, dtype=bool)
    placed = 0
    corridor_radius = None
    check_gentle = False
    if enable_extra_obstacles and is_connected and not demo_conflict:
        extra, placed, corridor_radius, check_gentle = _survey_place_extra_obstacles(
            free, support, terrain, required, trajectory if require_trajectory_clear else None,
            endpoints, headings, rng, bounds, resolution, vehicle_radius_m,
        )

    obstacle = base_observed | extra
    valid = bool(required_in_bounds and not support_conflict and
                 np.all((observations & ~obstacle)[required_pixels]))
    return observations, obstacle, {
        "mask_generation_semantics": SURVEY_SEMANTICS,
        "accepted_type": mode, "semantic_mode": mode,
        "trajectory_obstacle_mode": "endpoint_only",
        "proposed_type_counts": {proposed: 1}, "rejected_type_counts": {proposed: 1} if fallback else {},
        "rejection_reason_counts": {"coverage_fallback": 1} if fallback else {},
        "attempts": attempts, "sampling_attempts": attempts, "resamples": attempts - 1,
        "raw_connectivity_counts": {"connected": int(is_connected), "disconnected": int(not is_connected)},
        "config_space_connected": is_connected, "used_fallback": fallback,
        "minimum_scans": minimum_scans, "scans": scans,
        "mask_active": bool(not observations.all() or obstacle.any()),
        "has_large_cutout": not observations.all(), "has_small_obstacles": placed > 0,
        "has_route_local_obstacle": False, "has_global_entity_obstacles": placed > 0,
        "masked_fraction": float(1 - (observations & ~obstacle).mean()),
        "observed_fraction": float(observations.mean()),
        "base_obstacle_cell_count": int(base_observed.sum()), "extra_obstacle_cell_count": int(extra.sum()),
        "extra_obstacle_count": placed, "enable_extra_obstacles": bool(enable_extra_obstacles),
        **({"extra_obstacle_corridor_radius_m": corridor_radius,
            "extra_obstacle_gentle_checked": check_gentle} if enable_extra_obstacles else {}),
        "endpoint_corridor_meters": endpoint_corridor_m,
        "endpoint_protection_base_cells": int((base & endpoint_protection).sum()),
        "pcseg_obstacle_demo_conflict": demo_conflict, "configuration_support_conflict": support_conflict,
        "endpoint_corridor_valid": not support_conflict and bool((observations & ~obstacle)[required_pixels].all())
        if not require_trajectory_clear else bool(endpoint_in_bounds and support[endpoint_cells].all()),
        "demo_mask_valid": valid if require_trajectory_clear else None,
    }


def generate_survey_mask(shape, trajectory_xy=None, seed=0, *, return_metadata=False, **kwargs):
    """Return the float32 raster of observed free cells."""
    observed, obstacle, metadata = generate_survey_layers(shape, trajectory_xy, seed, **kwargs)
    mask = (observed & ~obstacle).astype(np.float32)
    return (mask, metadata) if return_metadata else mask
