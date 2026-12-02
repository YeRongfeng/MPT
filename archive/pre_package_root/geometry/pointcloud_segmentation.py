"""Dual-scale geometric obstacle segmentation in the map's local XY frame."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    grey_opening,
    map_coordinates,
)


OBSTACLE_SEGMENTATION_SEMANTICS = "dual_scale_csf_dbscan_v2"


def _lower_grid(x, y, z, x0, y0, shape, spacing):
    grid = np.full(shape, np.inf)
    rows = np.clip(np.floor((y - y0) / spacing).astype(int), 0, shape[0] - 1)
    cols = np.clip(np.floor((x - x0) / spacing).astype(int), 0, shape[1] - 1)
    np.minimum.at(grid, (rows, cols), z)
    missing = ~np.isfinite(grid)
    if missing.any():
        nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
        grid[missing] = grid[tuple(nearest[:, missing])]
    return grid


def _sample(grid, x, y, x0, y0, spacing):
    coords = [(y - y0) / spacing - 0.5, (x - x0) / spacing - 0.5]
    return map_coordinates(grid, coords, order=1, mode="nearest", prefilter=False)


def run_csf_pass(lx, ly, z, *, half, cloth_res_m, rigidness, iterations, gravity, pull):
    """Return fitted cloth heights at the input XY locations."""
    return _cloth_surface(lx, ly, z, half, cloth_res_m, rigidness, iterations, gravity, pull,
                          sample_xy=(lx, ly))


def _cloth_surface(lx, ly, z, half, cloth_res_m, rigidness, iterations, gravity, pull, *, sample_xy):
    """Drop a constrained cloth onto the inverted lower surface.

    Return the fitted ground height at each input XY. The cloth uses axial
    neighbors as springs and the inverted minimum-elevation raster as contact.
    """
    size = int(np.ceil(2 * half / cloth_res_m))
    x0 = -0.5 * size * cloth_res_m
    contact = _lower_grid(lx, ly, z, x0, x0, (size, size), cloth_res_m)
    cloth = np.full_like(contact, contact.min() - gravity)
    velocity = np.zeros_like(cloth)
    for _ in range(iterations):
        velocity += gravity
        cloth = np.minimum(cloth + velocity, contact)
        velocity[cloth == contact] = 0.0
        for _ in range(rigidness):
            padded = np.pad(cloth, 1, mode="edge")
            neighbors = (padded[:-2, 1:-1] + padded[2:, 1:-1] +
                         padded[1:-1, :-2] + padded[1:-1, 2:]) * 0.25
            cloth = np.minimum(cloth + pull * (neighbors - cloth), contact)
    return _sample(cloth, *sample_xy, x0, x0, cloth_res_m)


def segment_pointcloud_obstacles(
    xyz, *, bounds=(-10.0, 10.0, -10.0, 10.0), resolution=0.2,
    hag_thresh_m=0.22, dbscan_eps_m=0.65, dbscan_min_samples=3, pad_m=3.0,
):
    """Return point labels and a row-Y, column-X obstacle raster."""
    from scipy.spatial import cKDTree
    from sklearn.cluster import DBSCAN

    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    xmin, xmax, ymin, ymax = map(float, bounds)
    shape = (round((ymax - ymin) / resolution), round((xmax - xmin) / resolution))
    center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    half = max(xmax - xmin, ymax - ymin) / 2 + pad_m
    x, y = (xyz[:, :2] - center).T
    z = xyz[:, 2]
    finite = np.isfinite(xyz).all(axis=1)
    fit = finite & (np.abs(x) <= half) & (np.abs(y) <= half)
    hag = np.full(len(xyz), np.nan, dtype=np.float32)
    labels = np.zeros(len(xyz), dtype=bool)
    raster = np.zeros(shape, dtype=bool)

    macro_res = 1.6
    micro = dict(cloth_res_m=0.5, rigidness=3, iterations=80, gravity=0.075, pull=0.60)
    if fit.any():
        macro_size = int(np.ceil(2 * half / macro_res))
        origin = -macro_size * macro_res / 2
        # Raw airborne returns may include isolated points hundreds of meters
        # below their neighbors. Keep them in the output, out of cloth contact.
        fit_indices = np.flatnonzero(fit)
        fit_xy = xyz[fit, :2]
        if len(fit_indices) >= 8:
            _, neighbors = cKDTree(fit_xy).query(fit_xy, k=min(16, len(fit_indices)))
            reference = np.quantile(z[fit_indices[neighbors]], 0.25, axis=1)
            fit[fit_indices[z[fit_indices] < reference - 2.5]] = False
        low = _lower_grid(x[fit], y[fit], z[fit], origin, origin,
                          (macro_size, macro_size), macro_res)
        envelope = np.minimum.reduce([
            low,
            grey_opening(low, size=(3, 3)) + 0.55,
            grey_opening(low, size=(5, 5)) + 1.40,
        ])
        macro = _sample(envelope, x[finite], y[finite], origin, origin, macro_res)
        ground_candidate = fit.copy()
        ground_candidate[finite] &= z[finite] - macro <= 1.10
        if not ground_candidate.any():
            ground_candidate = fit
        # Fit on candidates, then evaluate on all points using the same cloth grid.
        micro_z = _cloth_surface(
            x[ground_candidate], y[ground_candidate], z[ground_candidate],
            half=half, **micro, sample_xy=(x[finite], y[finite]),
        )
        ground = np.minimum(micro_z, macro + 0.45)
        hag[finite] = z[finite] - ground
        core = (finite & (xyz[:, 0] >= xmin) & (xyz[:, 0] < xmax) &
                (xyz[:, 1] >= ymin) & (xyz[:, 1] < ymax))
        for threshold, eps, minimum in (
            (hag_thresh_m, dbscan_eps_m, dbscan_min_samples), (2.0, 1.0, 2)
        ):
            candidates = np.flatnonzero(core & (hag > threshold))
            if len(candidates) >= minimum:
                clusters = DBSCAN(eps=eps, min_samples=minimum).fit_predict(xyz[candidates, :2])
                labels[candidates[clusters >= 0]] = True
        rows = np.floor((xyz[labels, 1] - ymin) / resolution).astype(int)
        cols = np.floor((xyz[labels, 0] - xmin) / resolution).astype(int)
        raster[rows, cols] = True
        # Retain actual labeled points on the edge of the crop.
        raster = binary_fill_holes(raster | binary_closing(raster, structure=np.ones((3, 3))))

    obstacle_mask = raster.astype(np.float32)
    return {
        "obstacle_mask": obstacle_mask,
        "free_mask": 1.0 - obstacle_mask,
        "is_obstacle_point": labels,
        "hag": hag,
        "metadata": {
            "semantics": OBSTACLE_SEGMENTATION_SEMANTICS,
            "obstacle_fraction": float(raster.mean()),
            "obstacle_cell_count": int(raster.sum()),
            "point_count": len(xyz),
            "parameters": {
                "bounds": list(bounds), "resolution": resolution, "pad_m": pad_m,
                "hag_thresh_m": hag_thresh_m, "dbscan_eps_m": dbscan_eps_m,
                "dbscan_min_samples": dbscan_min_samples, "macro_res_m": macro_res,
                "macro_opening_offsets_m": [0.55, 1.40], "macro_canopy_hag_m": 1.10,
                "micro": micro, "micro_macro_cap_m": 0.45,
                "gross_below_surface_tolerance_m": 2.5,
                "high_tree_hag_m": 2.0, "high_tree_eps_m": 1.0, "high_tree_min_samples": 2,
            },
        },
    }


def _crop_local(xyz, center_xy, yaw_deg, extent):
    dx = xyz[:, 0] - center_xy[0]
    dy = xyz[:, 1] - center_xy[1]
    broad = (np.abs(dx) <= extent * np.sqrt(2)) & (np.abs(dy) <= extent * np.sqrt(2))
    angle = np.deg2rad(yaw_deg)
    cos_yaw, sin_yaw = np.cos(angle), np.sin(angle)
    x = cos_yaw * dx[broad] + sin_yaw * dy[broad]
    y = -sin_yaw * dx[broad] + cos_yaw * dy[broad]
    keep = (np.abs(x) <= extent) & (np.abs(y) <= extent)
    return np.column_stack((x[keep], y[keep], xyz[broad, 2][keep]))


def crop_laz_points(source_file, center_xy, yaw_deg, half_extent_m=10.0, pad_m=3.0):
    """Read a padded LAZ crop using the dataset generator's inverse yaw."""
    import laspy

    extent = half_extent_m + pad_m
    with laspy.open(source_file) as reader:
        pieces = [_crop_local(np.column_stack((chunk.x, chunk.y, chunk.z)), center_xy, yaw_deg, extent)
                  for chunk in reader.chunk_iterator(1_000_000)]
    return np.concatenate(pieces) if pieces else np.empty((0, 3))
