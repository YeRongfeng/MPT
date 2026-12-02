"""Physical-looking UAV observation masks for map-conditioned planning.

The returned mask has one meaning: cells that are both observed by the UAV
and not occupied by a detected local obstacle.  Sparse point-return dropout
is deliberately not used to carve holes in the observation footprint; it is a
rendering detail, not a change in the geometric map support.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple, Union

import numpy as np

from path_inputs import erode_mask_for_vehicle


FOREST_MASK_GENERATION_SEMANTICS = "uav_footprint_observation_forest_obstacles_v2"


def _path_pixels(points, shape, bounds, resolution):
    cols = np.floor((points[:, 0] - bounds[0]) / resolution).astype(int)
    rows = np.floor((points[:, 1] - bounds[2]) / resolution).astype(int)
    return np.clip(rows, 0, shape[0] - 1), np.clip(cols, 0, shape[1] - 1)


def _configuration_connected(mask, path, bounds, resolution, vehicle_radius_m):
    from scipy.ndimage import label

    configuration = erode_mask_for_vehicle(
        mask, vehicle_radius_meters=vehicle_radius_m, resolution=resolution,
    )
    components, _ = label(configuration > 0.5, structure=np.ones((3, 3), dtype=int))
    rows, cols = _path_pixels(path[[0, -1], :2], mask.shape, bounds, resolution)
    first, last = components[rows, cols]
    return bool(first != 0 and first == last)


def _layer_statistics(observed, obstacle, dense, bounds, resolution, vehicle_radius_m):
    rows, cols = _path_pixels(dense, observed.shape, bounds, resolution)
    blocked = obstacle[rows, cols]
    changes = np.flatnonzero(np.diff(np.pad(blocked.astype(np.int8), (1, 1))))
    longest = int(np.max(changes[1::2] - changes[::2])) if changes.size else 0
    connected = _configuration_connected(
        observed & ~obstacle, dense, bounds, resolution, vehicle_radius_m,
    )
    return {
        "demo_blocked_fraction": float(blocked.mean()),
        "demo_max_contiguous_blocked_fraction": float(longest / len(blocked)),
        "config_space_connected": connected,
        "raw_connectivity_counts": {"connected": int(connected), "disconnected": int(not connected)},
    }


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


def _generate_forest_layers(
    shape, path, seed, *, bounds, resolution, p_mask, scan_radius_m,
    corridor_spacing_m, random_scan_count, vehicle_radius_m, endpoint_corridor_m,
    require_trajectory_clear, complete_obs_obstacle_prob,
):
    """Versioned forest sampling; deliberately shares no RNG calls with v1."""
    from scipy.ndimage import binary_dilation
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(int(seed))
    partial = bool(rng.binomial(1, float(p_mask)))
    inject = partial or (
        (p_mask > 0.0 or complete_obs_obstacle_prob is not None)
        and rng.random() < (0.85 if complete_obs_obstacle_prob is None else complete_obs_obstacle_prob)
    )
    xmin, xmax, ymin, ymax = bounds
    grid_x, grid_y = _grid_centers(shape, bounds, resolution)

    def paint(target, center, radius):
        # Only touch the bounding rectangle of each circle (never a full-grid hypot).
        x, y = center
        c0 = max(0, int(np.floor((x - radius - xmin) / resolution)))
        c1 = min(shape[1], int(np.ceil((x + radius - xmin) / resolution)))
        r0 = max(0, int(np.floor((y - radius - ymin) / resolution)))
        r1 = min(shape[0], int(np.ceil((y + radius - ymin) / resolution)))
        if c1 > c0 and r1 > r0:
            target[r0:r1, c0:c1] |= (
                (grid_x[r0:r1, c0:c1] - x) ** 2
                + (grid_y[r0:r1, c0:c1] - y) ** 2 <= radius ** 2
            )

    # Keep endpoint headings from the supplied poses, or infer endpoint tangents
    # when the caller passes the dense XY B-spline used by the training loader.
    xy = path[:, :2]
    segment = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    nonzero = np.flatnonzero(segment > 1e-6)
    if path.shape[1] >= 3:
        directions = np.column_stack([np.cos(path[[0, -1], 2]), np.sin(path[[0, -1], 2])])
    elif nonzero.size:
        directions = np.stack([
            (xy[nonzero[0] + 1] - xy[nonzero[0]]) / segment[nonzero[0]],
            (xy[nonzero[-1] + 1] - xy[nonzero[-1]]) / segment[nonzero[-1]],
        ])
    else:
        directions = np.array([[1., 0.], [1., 0.]])
    distances = np.linspace(0., endpoint_corridor_m, max(1, int(np.ceil(endpoint_corridor_m / (0.5 * resolution)))) + 1)
    endpoint_centers = np.concatenate([
        xy[0] + distances[:, None] * directions[0],
        xy[-1] - distances[:, None] * directions[1],
    ])
    radius_pixels = int(np.ceil(vehicle_radius_m / resolution))
    endpoint_protection = np.zeros(shape, dtype=bool)
    for center in endpoint_centers:
        paint(endpoint_protection, center, (radius_pixels + 1) * resolution)

    dense = _resample_path(xy, min(0.05, resolution * 0.25))
    path_for_distance = np.concatenate([dense, xy])
    tree = cKDTree(path_for_distance)
    # Raster clearance removes precisely those obstacle pixels that could
    # invalidate a reference centerline under the caller's disk erosion.
    rows, cols = _path_pixels(path_for_distance, shape, bounds, resolution)
    route_raster = np.zeros(shape, dtype=bool)
    route_raster[rows, cols] = True
    yy, xx = np.mgrid[-radius_pixels:radius_pixels + 1, -radius_pixels:radius_pixels + 1]
    footprint = xx * xx + yy * yy <= radius_pixels ** 2
    route_protection = binary_dilation(route_raster, structure=footprint)

    observed = np.ones(shape, dtype=bool)
    centers = []
    if partial:
        # Same independent survey waypoints, interpolation and protected
        # corridor construction as v1, rendered through local slices.
        margin = min(scan_radius_m, 1.0)
        random_centers = np.column_stack([
            rng.uniform(xmin + margin, xmax - margin, int(random_scan_count)),
            rng.uniform(ymin + margin, ymax - margin, int(random_scan_count)),
        ]).astype(np.float32)
        centers = [random_centers[0].copy()]
        survey_step = min(0.80 * scan_radius_m, corridor_spacing_m)
        for index in rng.permutation(len(random_centers))[1:]:
            start = centers[-1].copy()
            target = random_centers[index]
            count = max(1, int(np.ceil(float(np.linalg.norm(target - start)) / survey_step)))
            centers.extend([(start + step / count * (target - start)).astype(np.float32) for step in range(1, count + 1)])
        observed[:] = False
        for center in centers:
            paint(observed, center, scan_radius_m)
        corridor_radius = max(vehicle_radius_m + 0.25, 0.5 * scan_radius_m)
        distance_field = tree.query(
            np.column_stack([grid_x.ravel(), grid_y.ravel()]),
            distance_upper_bound=corridor_radius,
        )[0].reshape(shape)
        observed |= distance_field <= corridor_radius
        observed |= route_protection | endpoint_protection

    obstacle = np.zeros(shape, dtype=bool)
    # Sample inside the local forest, rather than the canonical padding ring.
    low = np.maximum(xy.min(axis=0) - 5.5, [xmin + 0.5, ymin + 0.5])
    high = np.minimum(xy.max(axis=0) + 5.5, [xmax - 0.5, ymax - 0.5])
    placed = near_count = blocking_count = rejected_connectivity = 0
    density = "none"
    target_count = 0

    def accept(circles, *, clear):
        nonlocal obstacle, rejected_connectivity
        if clear:
            for center, radius in circles:
                if tree.query(center)[0] < radius + vehicle_radius_m + 0.35:
                    return False
        candidate = np.zeros(shape, dtype=bool)
        for center, radius in circles:
            paint(candidate, center, radius)
        candidate &= observed & ~endpoint_protection
        if require_trajectory_clear:
            candidate &= ~route_protection
        if not np.any(candidate & ~obstacle):
            return False
        combined = obstacle | candidate
        if not require_trajectory_clear and not _configuration_connected(
            observed & ~combined, path, bounds, resolution, vehicle_radius_m,
        ):
            rejected_connectivity += 1
            return False
        obstacle = combined
        return True

    def near_center(clearance):
        index = int(rng.integers(max(1, int(.12 * len(dense))), max(2, int(.88 * len(dense)))))
        point = dense[index]
        chord = xy[-1] - xy[0]
        chord_length2 = float(chord @ chord)
        if chord_length2 > 1e-8:
            projection = xy[0] + np.clip((point - xy[0]) @ chord / chord_length2, 0., 1.) * chord
            inward = projection - point
            if np.linalg.norm(inward) > clearance + .15 and rng.random() < .6:
                return point + rng.uniform(.55, 1.) * inward
        tangent = dense[min(index + 1, len(dense) - 1)] - dense[max(0, index - 1)]
        normal = np.array([-tangent[1], tangent[0]]) / max(float(np.linalg.norm(tangent)), 1e-8)
        return point + rng.choice([-1., 1.]) * (clearance + rng.uniform(.15, 2.)) * normal

    if inject:
        tier = int(rng.choice(3, p=[.25, .50, .25]))
        density = ("sparse", "medium", "dense")[tier]
        target_count = int(rng.integers((5, 9, 15)[tier], (9, 15, 21)[tier]))
        if not require_trajectory_clear and rng.random() < .60:
            for _ in range(int(rng.integers(1, 3))):
                for _attempt in range(32):
                    index = int(rng.integers(int(.18 * len(dense)), max(int(.18 * len(dense)) + 1, int(.82 * len(dense)))))
                    angle = rng.uniform(0., 2. * np.pi)
                    center = dense[index] + rng.uniform(0., .35) * np.array([np.cos(angle), np.sin(angle)])
                    if accept([(center, float(rng.uniform(.25, .45)))], clear=False):
                        placed += 1
                        blocking_count += 1
                        break
        remaining = target_count - placed
        if require_trajectory_clear:
            target_near = int(rng.integers(int(np.ceil(.40 * remaining)), int(np.floor(.50 * remaining)) + 1))
        else:
            target_near = int(round(remaining * rng.uniform(.40, .50)))
        for entity_index in range(target_count - placed):
            near = entity_index < target_near
            cluster = rng.random() < .30
            for _attempt in range(64):
                radius = float(rng.uniform(.18, .38) if cluster else rng.uniform(.20, .45))
                center = near_center(radius + vehicle_radius_m + .35) if near else rng.uniform(low, high)
                if np.any(center < low) or np.any(center > high):
                    continue
                circles = [(center, radius)]
                if cluster:
                    # Overlapping lobes, with the specified physical offsets.
                    for _ in range(int(rng.integers(1, 3))):
                        lobe_radius = float(rng.uniform(.18, .38))
                        offset = rng.uniform(.20, min(.45, radius + lobe_radius))
                        angle = rng.uniform(0., 2. * np.pi)
                        circles.append((center + offset * np.array([np.cos(angle), np.sin(angle)]), lobe_radius))
                # Keep remaining entities clear in both stages; designated
                # blockers alone control Stage 2's intervention probability.
                if accept(circles, clear=True):
                    placed += 1
                    near_count += int(near)
                    break

    mask = observed & ~obstacle
    semantic_mode = (
        "uav_observation_with_forest_obstacles_v2" if partial else
        "complete_observation_with_forest_obstacles_v2" if obstacle.any() else "complete"
    )
    metadata = {
        "mask_active": bool(not mask.all()),
        "semantic_mode": semantic_mode,
        "mask_generation_semantics": FOREST_MASK_GENERATION_SEMANTICS,
        "obstacle_profile": "forest_v2",
        "accepted_type": "uav_observation" if partial else semantic_mode,
        "sampling_attempts": 1, "attempts": 1, "resamples": 0,
        "proposed_type_counts": {semantic_mode: 1},
        "rejected_type_counts": {}, "rejection_reason_counts": {},
        "trajectory_obstacle_mode": "near_route_nonblocking" if require_trajectory_clear else "on_route_allowed",
        "observed_fraction": float(observed.mean()),
        "obstacle_fraction": float(obstacle.mean()),
        "masked_fraction": float(1. - mask.mean()),
        "placed_obstacle_count": placed, "near_route_obstacle_count": near_count,
        "blocking_obstacle_count": blocking_count,
        "obstacle_count": target_count, "density_tier": density,
        "connectivity_rejected_obstacle_count": rejected_connectivity,
        "scan_center_count": len(centers), "corridor_anchor_count": 0,
        "endpoint_corridor_m": float(endpoint_corridor_m),
        "endpoint_protection_fraction": float(endpoint_protection.mean()),
    }
    metadata.update(_layer_statistics(observed, obstacle, dense, bounds, resolution, vehicle_radius_m))
    return observed, obstacle, metadata


def _disk_union(grid_x, grid_y, grid_points, centers_to_render, radius_m):
    """Use the tree for candidate selection and float32 for pixel membership."""
    from scipy.spatial import cKDTree

    centers = np.asarray(centers_to_render, dtype=np.float32)
    if not len(centers):
        return np.zeros(grid_x.shape, dtype=bool)
    radius = float(radius_m)
    radius_squared = radius * radius
    band = max(1e-3, 4 * np.finfo(np.float32).eps * radius)
    tree = cKDTree(centers.astype(np.float64))
    dist, idx = tree.query(grid_points, k=1, distance_upper_bound=radius + band)
    gx, gy = grid_x.ravel(), grid_y.ravel()
    found = idx < len(centers)
    nearest = centers[idx[found]]
    dx = gx[found] - nearest[:, 0]
    dy = gy[found] - nearest[:, 1]
    inside = np.zeros(gx.size, dtype=bool)
    inside[found] = dx * dx + dy * dy <= radius_squared
    # A nearby center can round inside even when the double-precision nearest
    # rounds outside. A positive float32 witness already proves membership.
    ambiguous = np.flatnonzero(~inside & (np.abs(dist - radius) <= band))
    for pixel, candidates in zip(ambiguous, tree.query_ball_point(grid_points[ambiguous], radius + band)):
        dx = gx[pixel] - centers[candidates, 0]
        dy = gy[pixel] - centers[candidates, 1]
        inside[pixel] = np.any(dx * dx + dy * dy <= radius_squared)
    return inside.reshape(grid_x.shape)


def generate_uav_observation_layers(
    shape: Tuple[int, int],
    trajectory_xy: np.ndarray,
    seed: int,
    *,
    bounds: Tuple[float, float, float, float] = (-10.0, 10.0, -10.0, 10.0),
    resolution: float = 0.2,
    p_mask: float = 1.0,
    scan_radius_m: float = 2.5,
    corridor_spacing_m: float = 3.0,
    random_scan_count: int = 7,
    vehicle_radius_m: float = 0.35,
    endpoint_corridor_m: float = 0.5,
    require_trajectory_clear: bool = True,
    obstacle_profile: str = "v1",
    complete_obs_obstacle_prob: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Return the separately sampled observation and obstacle layers, before footprint erosion.

    The UAV scan centers are independent map-wide waypoints connected into a
    survey path.  The vehicle reference route is rendered only as a protected
    observation corridor, never as survey waypoints.  Small circular obstacle
    footprints are sampled only inside the observed region; in Stage 1 they
    are kept away from the reference route so the demonstration remains
    feasible. ``forest_v2`` separates the observation draw from forest density
    and enforces configuration-space connectivity. Its complete-observation
    obstacle probability defaults to 0.85; p_mask=0 disables augmentation unless
    complete_obs_obstacle_prob is explicitly supplied. The v1 RNG stream and
    pixel outputs remain frozen.
    """
    shape = tuple(int(value) for value in shape)
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError(f"shape must be a positive (H,W), got {shape}")
    path = np.asarray(trajectory_xy, dtype=np.float32)
    if path.ndim != 2 or path.shape[0] < 2 or path.shape[1] < 2:
        raise ValueError(f"trajectory_xy must be (N,>=2), got {path.shape}")
    if not 0.0 <= float(p_mask) <= 1.0:
        raise ValueError("p_mask must be in [0,1]")
    if float(scan_radius_m) <= 0.0 or float(corridor_spacing_m) <= 0.0:
        raise ValueError("scan_radius_m and corridor_spacing_m must be positive")
    if float(vehicle_radius_m) < 0.0 or float(endpoint_corridor_m) < 0.0:
        raise ValueError("vehicle_radius_m and endpoint_corridor_m must be non-negative")
    xmin, xmax, ymin, ymax = (float(value) for value in bounds)
    if xmax <= xmin or ymax <= ymin or float(resolution) <= 0.0:
        raise ValueError("invalid bounds or resolution")
    if obstacle_profile not in {"v1", "forest_v2"}:
        raise ValueError("obstacle_profile must be v1 or forest_v2")
    if complete_obs_obstacle_prob is not None and not 0.0 <= complete_obs_obstacle_prob <= 1.0:
        raise ValueError("complete_obs_obstacle_prob must be in [0,1]")
    if obstacle_profile == "forest_v2":
        return _generate_forest_layers(
            shape, path, seed, bounds=bounds, resolution=float(resolution), p_mask=float(p_mask),
            scan_radius_m=float(scan_radius_m), corridor_spacing_m=float(corridor_spacing_m),
            random_scan_count=random_scan_count, vehicle_radius_m=float(vehicle_radius_m),
            endpoint_corridor_m=float(endpoint_corridor_m), require_trajectory_clear=require_trajectory_clear,
            complete_obs_obstacle_prob=complete_obs_obstacle_prob,
        )

    rng = np.random.default_rng(int(seed))
    if not bool(rng.binomial(1, float(p_mask))):
        full = np.ones(shape, dtype=bool)
        metadata = {
            "mask_active": False,
            "semantic_mode": "complete",
            "mask_generation_semantics": "uav_footprint_observation_circle_obstacles_v1",
            "accepted_type": "complete",
            "sampling_attempts": 1,
            "attempts": 1,
            "resamples": 0,
            "proposed_type_counts": {"complete": 1},
            "rejected_type_counts": {},
            "rejection_reason_counts": {},
            "raw_connectivity_counts": {"connected": 1, "disconnected": 0},
            "trajectory_obstacle_mode": "none",
            "demo_blocked_fraction": 0.0,
            "demo_max_contiguous_blocked_fraction": 0.0,
            "masked_fraction": 0.0,
            "observed_fraction": 1.0,
            "obstacle_fraction": 0.0,
            "scan_center_count": 0,
            "placed_obstacle_count": 0,
            "config_space_connected": True,
        }
        return full, np.zeros(shape, dtype=bool), metadata

    grid_x, grid_y = _grid_centers(shape, bounds, resolution)
    margin = min(float(scan_radius_m), 1.0)
    random_centers = np.column_stack(
        [
            rng.uniform(xmin + margin, xmax - margin, int(random_scan_count)),
            rng.uniform(ymin + margin, ymax - margin, int(random_scan_count)),
        ]
    ).astype(np.float32)

    # Connect every random excursion with bounded interpolation.  The mask is
    # built from this continuous survey route, rather than isolated disks, so
    # adjacent scans cannot leave visual or geometric breaks.
    survey_step = min(0.80 * float(scan_radius_m), float(corridor_spacing_m))
    # Survey waypoints are map-wide and independent of the car trajectory.
    # The demonstration route is handled separately as a protected corridor.
    survey_points = [random_centers[0].copy()]

    def append_segment(target: np.ndarray) -> None:
        start = np.asarray(survey_points[-1], dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        count = max(1, int(np.ceil(float(np.linalg.norm(target - start)) / survey_step)))
        for step in range(1, count + 1):
            fraction = step / float(count)
            survey_points.append((start + fraction * (target - start)).astype(np.float32))

    random_order = rng.permutation(len(random_centers))
    for random_index in random_order[1:]:
        append_segment(random_centers[random_index])
    centers = np.asarray(survey_points, dtype=np.float32)

    def disk(center: np.ndarray, radius_m: float) -> np.ndarray:
        return np.hypot(grid_x - float(center[0]), grid_y - float(center[1])) <= float(radius_m)

    grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel())).astype(np.float64)

    def disks(centers_to_render: np.ndarray, radius_m: float) -> np.ndarray:
        return _disk_union(grid_x, grid_y, grid_points, centers_to_render, radius_m)

    # The reference route is used only as a coverage constraint, not as the
    # UAV route.  It is sampled densely for obstacle clearance checks.
    path_xy = path[:, :2]
    path_segment_lengths = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    path_cumulative = np.concatenate(([0.0], np.cumsum(path_segment_lengths)))
    dense_distances = np.linspace(
        0.0,
        float(path_cumulative[-1]),
        max(200, path.shape[0] * 8),
    )
    dense = np.stack(
        [
            np.interp(
                dense_distances,
                path_cumulative,
                path_xy[:, axis],
            )
            for axis in range(2)
        ],
        axis=1,
    )
    protected_corridor = disks(
        dense,
        max(float(vehicle_radius_m) + 0.25, 0.5 * float(scan_radius_m)),
    )

    if path.shape[1] >= 3:
        start_direction = np.asarray(
            [np.cos(path[0, 2]), np.sin(path[0, 2])], dtype=np.float32
        )
        goal_direction = np.asarray(
            [np.cos(path[-1, 2]), np.sin(path[-1, 2])], dtype=np.float32
        )
    else:
        nonzero_segments = np.flatnonzero(path_segment_lengths > 1e-6)
        if nonzero_segments.size == 0:
            start_direction = goal_direction = np.asarray(
                [1.0, 0.0], dtype=np.float32
            )
        else:
            start_segment = int(nonzero_segments[0])
            goal_segment = int(nonzero_segments[-1])
            start_direction = (
                path_xy[start_segment + 1] - path_xy[start_segment]
            ) / path_segment_lengths[start_segment]
            goal_direction = (
                path_xy[goal_segment + 1] - path_xy[goal_segment]
            ) / path_segment_lengths[goal_segment]

    endpoint_steps = max(
        1, int(np.ceil(float(endpoint_corridor_m) / (0.5 * float(resolution))))
    )
    endpoint_distances = np.linspace(
        0.0,
        float(endpoint_corridor_m),
        endpoint_steps + 1,
        dtype=np.float32,
    )
    endpoint_centers = np.concatenate(
        [
            path_xy[0][None] + endpoint_distances[:, None] * start_direction[None],
            path_xy[-1][None] - endpoint_distances[:, None] * goal_direction[None],
        ],
        axis=0,
    )
    # The caller converts this geometric mask to vehicle configuration space.
    # Protect one extra raster cell so the exact endpoint-yaw centerlines remain
    # valid after that erosion, including at sub-cell endpoint locations.
    erosion_radius_pixels = int(
        np.ceil(float(vehicle_radius_m) / float(resolution))
    )
    endpoint_protection = disks(
        endpoint_centers,
        (erosion_radius_pixels + 1) * float(resolution),
    )
    observed = (
        disks(centers, float(scan_radius_m))
        | protected_corridor
        | endpoint_protection
    )
    obstacle = np.zeros(shape, dtype=bool)
    obstacle_count = int(rng.integers(2, 5))
    placed_obstacle_count = 0
    path_for_distance = dense[:: max(1, len(dense) // 200)]
    for _ in range(obstacle_count):
        for _attempt in range(64):
            center = np.asarray(
                [rng.uniform(xmin + 0.5, xmax - 0.5), rng.uniform(ymin + 0.5, ymax - 0.5)],
                dtype=np.float32,
            )
            radius = float(rng.uniform(0.25, 0.55))
            if not bool(np.any(disk(center, radius))):
                continue
            if require_trajectory_clear:
                if float(np.min(np.linalg.norm(path_for_distance - center[None, :], axis=1))) < (
                    radius + float(vehicle_radius_m) + 0.35
                ):
                    continue
            candidate = disk(center, radius)
            if np.any(candidate & observed & ~endpoint_protection & ~obstacle):
                placed_obstacle_count += 1
            obstacle |= candidate & observed
            break

    # Stage 2 may place obstacles on the old route, but the planning task still
    # has fixed feasible endpoint poses. Only the route interior may be blocked.
    obstacle &= ~endpoint_protection
    mask = (observed & ~obstacle).astype(np.float32)
    metadata = {
        "mask_active": True,
        "semantic_mode": "uav_observation_with_local_obstacles",
        "mask_generation_semantics": "uav_footprint_observation_circle_obstacles_v1",
        "accepted_type": "uav_observation",
        "sampling_attempts": 1,
        "attempts": 1,
        "resamples": 0,
        "proposed_type_counts": {"uav_observation": 1},
        "rejected_type_counts": {},
        "rejection_reason_counts": {},
        "raw_connectivity_counts": {"connected": 1, "disconnected": 0},
        "trajectory_obstacle_mode": (
            "near_route_nonblocking" if require_trajectory_clear else "on_route_allowed"
        ),
        "demo_blocked_fraction": 0.0,
        "demo_max_contiguous_blocked_fraction": 0.0,
        "masked_fraction": float(1.0 - mask.mean()),
        "observed_fraction": float(observed.mean()),
        "obstacle_fraction": float(obstacle.mean()),
        "scan_center_count": int(len(centers)),
        # No UAV waypoint is derived from the car route; the corridor is a
        # separate protected constraint rendered after the independent survey.
        "corridor_anchor_count": 0,
        "random_scan_count": int(len(random_centers)),
        "survey_path_count": int(len(centers)),
        "survey_max_step_m": float(np.linalg.norm(np.diff(centers, axis=0), axis=1).max()),
        "scan_radius_m": float(scan_radius_m),
        "obstacle_count": int(obstacle_count),
        "placed_obstacle_count": placed_obstacle_count,
        "endpoint_corridor_m": float(endpoint_corridor_m),
        "endpoint_protection_fraction": float(endpoint_protection.mean()),
    }
    metadata.update(_layer_statistics(observed, obstacle, dense, bounds, resolution, vehicle_radius_m))
    return observed, obstacle, metadata


def generate_uav_observation_mask(
    shape: Tuple[int, int], trajectory_xy: np.ndarray, seed: int, *,
    bounds: Tuple[float, float, float, float] = (-10.0, 10.0, -10.0, 10.0),
    resolution: float = 0.2, p_mask: float = 1.0, scan_radius_m: float = 2.5,
    corridor_spacing_m: float = 3.0, random_scan_count: int = 7,
    vehicle_radius_m: float = 0.35, endpoint_corridor_m: float = 0.5,
    require_trajectory_clear: bool = True, return_metadata: bool = False,
    obstacle_profile: str = "v1", complete_obs_obstacle_prob: float | None = None,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, object]]]:
    """Return the training mask of observed cells outside obstacle footprints."""
    observed, obstacle, metadata = generate_uav_observation_layers(
        shape, trajectory_xy, seed, bounds=bounds, resolution=resolution, p_mask=p_mask,
        scan_radius_m=scan_radius_m, corridor_spacing_m=corridor_spacing_m,
        random_scan_count=random_scan_count, vehicle_radius_m=vehicle_radius_m,
        endpoint_corridor_m=endpoint_corridor_m, require_trajectory_clear=require_trajectory_clear,
        obstacle_profile=obstacle_profile, complete_obs_obstacle_prob=complete_obs_obstacle_prob,
    )
    mask = (observed & ~obstacle).astype(np.float32)
    return (mask, metadata) if return_metadata else mask


UAV_V3_MASK_GENERATION_SEMANTICS = "uav_coverage_viewshed_pcseg_v3"


def _v3_coverage_route(mode, bounds, endpoints, rng):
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
def _v3_disk_and_rays(radius_m, resolution, width):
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


def _v3_scan(observed, terrain, row, col, offsets, rays, fractions, ray_interior):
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


def _v3_cells(polyline, shape, bounds, resolution):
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


def _v3_required_observed(observed, pixels, closing):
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


def _v3_place_extra_obstacles(free, support, terrain, required, trajectory, endpoints, headings,
                              rng, bounds, resolution, vehicle_radius_m):
    from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label

    shape = free.shape
    extra = np.zeros_like(free)
    endpoint_pixels = _path_pixels(endpoints[:, :2], shape, bounds, resolution)
    neighborhood = np.ones((3, 3), dtype=bool)
    traversable = free & support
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
    if level is None:
        return extra, 0, None, False
    corridor, check_gentle, corridor_radius, kernel = level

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
        target = int(rng.integers(2, 8))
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
    for _ in range(target * 12):
        if rng.random() < .6:
            if trajectory is None:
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
        if trajectory is not None and not demo_safe[rr, cc].all():
            continue

        # A patch clear before placement leaves a connected ring after erosion.
        # Its padding covers both erosion of the ring and dilation of the object.
        r0, r1 = rr.min() - margin, rr.max() + margin + 1
        c0, c1 = cc.min() - margin, cc.max() + margin + 1
        patch = np.s_[r0:r1, c0:c1]
        er, ec = endpoint_pixels
        contains_endpoint = ((er >= r0) & (er < r1) & (ec >= c0) & (ec < c1)).any()
        clear_ring = (r0 >= 0 and c0 >= 0 and r1 <= height and c1 <= width and
                      not contains_endpoint and corridor[patch].all() and not extra[patch].any())
        extra[rr, cc] = True
        if clear_ring or connected(corridor & ~extra, kernel):
            placed += 1
            if placed == target:
                break
        else:
            extra[rr, cc] = False
    return extra, placed, corridor_radius, check_gentle


def generate_uav_v3_observation_layers(
    shape, trajectory_xy=None, seed=0, *, elevation=None, base_obstacle_mask=None,
    bounds=(-10.0, 10.0, -10.0, 10.0), resolution=0.2, p_mask=1.0,
    vehicle_radius_m=0.2, endpoint_corridor_m=0.5, require_trajectory_clear=True,
    enable_extra_obstacles=False, start_pose=None, goal_pose=None,
    configuration_support=None, additional_required_paths=(),
):
    """Return observed cells, visible obstacles and metadata for the v3 mask.

    Independent mode takes endpoint poses explicitly and never touches a
    trajectory argument. Complete mode is the fully surveyed condition.
    """
    from scipy.ndimage import binary_closing, binary_dilation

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
        pixels, in_bounds = _v3_cells(corridor, shape, bounds, resolution)
        endpoint_cells[pixels] = True
        endpoint_in_bounds &= in_bounds
    endpoint_protection = binary_dilation(endpoint_cells, structure=footprint)
    base_unprotected = base & ~endpoint_protection

    required = endpoint_cells.copy()
    required_in_bounds = endpoint_in_bounds
    if require_trajectory_clear:
        for path in (trajectory, *additional_required_paths):
            pixels, in_bounds = _v3_cells(path, shape, bounds, resolution)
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
        first, last = components[_path_pixels(endpoints[:, :2], shape, bounds, resolution)]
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
        offsets, rays, fractions, ray_interior = _v3_disk_and_rays(3.6, resolution, shape[1])
        candidates = (mode,) if mode == "boustrophedon" else (mode, "boustrophedon")
        for attempt, candidate in enumerate(candidates, 1):
            attempts = attempt
            observations = endpoint_protection.copy()
            route = _v3_coverage_route(candidate, bounds, endpoints, rng)
            rows, cols = _path_pixels(route, shape, bounds, resolution)
            extra_scans = max(1, int(np.ceil(len(rows) * rng.uniform(.02, .25))))
            allowed_scan_count = len(rows) if require_trajectory_clear else max(
                1, int(np.ceil(len(rows) * rng.uniform(.42, .85)))
            )
            minimum_scans = 0
            for scans, (row, col) in enumerate(zip(rows, cols), 1):
                _v3_scan(observations, terrain, row, col, offsets, rays, fractions, ray_interior)
                if require_trajectory_clear:
                    if not minimum_scans and _v3_required_observed(observations, required_pixels, closing):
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
        extra, placed, corridor_radius, check_gentle = _v3_place_extra_obstacles(
            free, support, terrain, required, trajectory if require_trajectory_clear else None,
            endpoints, headings, rng, bounds, resolution, vehicle_radius_m,
        )

    obstacle = base_observed | extra
    valid = bool(required_in_bounds and not support_conflict and
                 np.all((observations & ~obstacle)[required_pixels]))
    return observations, obstacle, {
        "mask_generation_semantics": UAV_V3_MASK_GENERATION_SEMANTICS,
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


def generate_uav_v3_observation_mask(shape, trajectory_xy=None, seed=0, *, return_metadata=False, **kwargs):
    """Return the float32 raster of observed free cells."""
    observed, obstacle, metadata = generate_uav_v3_observation_layers(shape, trajectory_xy, seed, **kwargs)
    mask = (observed & ~obstacle).astype(np.float32)
    return (mask, metadata) if return_metadata else mask
