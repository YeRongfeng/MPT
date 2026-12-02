"""Physical heading stability fields and published dataset cache format."""

import hashlib
import math

import numpy as np
import torch

from path_meanflow.config import SAFETY_COST_CONFIG

STABILITY_MAP_FORMAT_VERSION = 4
# On-disk metadata of the immutable forest dataset.
STABILITY_MAP_SEMANTIC_VERSION = "yaw_esdf_hwy_decoded_full_normal_world_xy_rectangle_v5"


def stability_source_map_sha256(map_file, chunk_bytes=1024 * 1024):
    """Return the content hash binding a stability cache to ``map.p``."""
    digest = hashlib.sha256()
    with open(map_file, "rb") as handle:
        while True:
            chunk = handle.read(int(chunk_bytes))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stability_cache_is_compatible(
    cached,
    *,
    map_shape,
    resolution,
    yaw_bins,
    yaw_weight,
    source_map_sha256,
):
    """Validate both geometry and semantic provenance of a loaded NPZ."""
    try:
        return (
            cached["yaw_stability"].shape == (*tuple(map_shape), int(yaw_bins))
            and cached["cost_map"].shape == (*tuple(map_shape), int(yaw_bins))
            and int(cached["format_version"].item())
            == STABILITY_MAP_FORMAT_VERSION
            and str(cached["semantic_version"].item())
            == STABILITY_MAP_SEMANTIC_VERSION
            and str(cached["source_map_sha256"].item())
            == str(source_map_sha256)
            and np.allclose(
                cached["stability_geometry_meters"],
                [SAFETY_COST_CONFIG.stability_h_meters,
                 SAFETY_COST_CONFIG.stability_a_meters,
                 SAFETY_COST_CONFIG.stability_b_meters],
                rtol=0.0, atol=1e-12,
            )
            and int(cached["yaw_bins"].item()) == int(yaw_bins)
            and np.isclose(
                float(cached["voxel_size_xy"].item()),
                float(resolution),
                atol=1e-6,
                rtol=0.0,
            )
            and np.isclose(
                float(cached["yaw_weight"].item()),
                float(yaw_weight),
                atol=1e-6,
                rtol=0.0,
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def compute_map_yaw_bins(normal_x, normal_y, normal_z, yaw_bins=18):
    """World-XY yaw, full normal orientation, x=max/y=min support rectangle.

    Saved training normals are (-raw_x,-raw_y,raw_z). Avoid world-angle interval splitting at the +/-pi seam.
    Parameters remain effective screen dimensions, not true vehicle geometry.
    """
    nx = torch.as_tensor(normal_x, dtype=torch.float32)
    ny = torch.as_tensor(normal_y, dtype=nx.dtype, device=nx.device)
    nz = torch.as_tensor(normal_z, dtype=nx.dtype, device=nx.device)
    nx, ny = -nx, -ny
    h = SAFETY_COST_CONFIG.stability_h_meters
    min_edge = SAFETY_COST_CONFIG.stability_a_meters
    max_edge = SAFETY_COST_CONFIG.stability_b_meters
    sign = torch.where(nz < 0, -1.0, 1.0)
    nx, ny, nz = nx * sign, ny * sign, nz * sign
    norm = torch.sqrt(nx.square() + ny.square() + nz.square())
    valid = torch.isfinite(norm) & (norm > 1e-12) & (nz > 1e-6)
    nz_unit = nz / norm.clamp_min(1e-12)
    slope_shift = h * torch.hypot(nx, ny) / nz.clamp_min(1e-12)
    alpha = torch.atan2(ny, nx)
    yaw = -torch.pi + torch.arange(yaw_bins, device=nx.device) * (2 * torch.pi / yaw_bins)
    delta = yaw - alpha[..., None]
    beta = torch.atan2(nz_unit[..., None] * torch.sin(delta), torch.cos(delta))
    px = slope_shift[..., None] * torch.cos(beta)
    py = slope_shift[..., None] * torch.sin(beta)
    # Positive support margin; exact contact with an edge is not interior.
    return (valid[..., None] & (px.abs() < max_edge) &
            (py.abs() < min_edge)).to(torch.float32)


def compute_world_map_yaw_bins(normal_x, normal_y, normal_z, yaw_bins=18):
    """World-frame normals; saved-map inputs use compute_map_yaw_bins."""
    nx = torch.as_tensor(normal_x, dtype=torch.float32)
    ny = torch.as_tensor(normal_y, dtype=nx.dtype, device=nx.device)
    return compute_map_yaw_bins(-nx, -ny, normal_z, yaw_bins=yaw_bins)


def generate_sdf_from_yaw_stability(
    yaw_stability,            # torch.Tensor or np.ndarray, shape (H,W,Y), 1 safe / 0 occupied
    voxel_size_xy=0.1,
    yaw_weight=0.2,
):
    """
    返回带符号的 ESDF（signed distance）：内部为负，边界为 0，外部为正。
    与 generate_cost_map_from_yaw_stability 类似，但只返回 esdf（不做 sigmoid / cost 映射）。
    返回类型与输入一致（输入为 torch 则返回 torch.Tensor，否则返回 numpy.ndarray）。
    """
    input_is_torch = isinstance(yaw_stability, torch.Tensor)
    if input_is_torch:
        device = yaw_stability.device
        ys = yaw_stability.detach().to('cpu').numpy()
    else:
        ys = np.asarray(yaw_stability)

    H, W, Y = ys.shape
    occupied = (ys <= 0.5)

    # scipy's EDT assumes an implicit background when no target voxel exists.
    # Handle uniform maps explicitly so they do not acquire a position-dependent
    # pseudo-distance unrelated to the finite map.
    max_xy = math.hypot(H * voxel_size_xy, W * voxel_size_xy)
    max_yaw = math.pi * yaw_weight
    max_dist = math.sqrt(max_xy**2 + max_yaw**2) + 1.0
    if not occupied.any():
        esdf = np.full((H, W, Y), max_dist, dtype=np.float32)
        if input_is_torch:
            return torch.from_numpy(esdf).to(device=device, dtype=torch.float32)
        return esdf
    if occupied.all():
        esdf = np.full((H, W, Y), -max_dist, dtype=np.float32)
        if input_is_torch:
            return torch.from_numpy(esdf).to(device=device, dtype=torch.float32)
        return esdf

    from scipy.ndimage import distance_transform_edt
    delta_theta = 2.0 * math.pi / float(Y)
    sampling = (voxel_size_xy, voxel_size_xy, yaw_weight * delta_theta)

    # 三倍平铺处理周期性
    occupied_tiled = np.concatenate([occupied, occupied, occupied], axis=2)  # (H,W,3Y)

    inv = ~occupied_tiled
    dist_to_occupied = distance_transform_edt(inv, sampling=sampling)
    dist_to_free = distance_transform_edt(occupied_tiled, sampling=sampling)

    signed_tiled = dist_to_occupied - dist_to_free  # 内部为负，外部为正
    esdf = signed_tiled[:, :, Y:2*Y].astype(np.float32)  # 取中段

    if input_is_torch:
        return torch.from_numpy(esdf).to(device=device, dtype=torch.float32)
    return esdf
