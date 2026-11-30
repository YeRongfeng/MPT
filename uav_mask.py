"""Physical-looking UAV observation masks for map-conditioned planning.

The returned mask has one meaning: cells that are both observed by the UAV
and not occupied by a detected local obstacle.  Sparse point-return dropout
is deliberately not used to carve holes in the observation footprint; it is a
rendering detail, not a change in the geometric map support.
"""

from __future__ import annotations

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
