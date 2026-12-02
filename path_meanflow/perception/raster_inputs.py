"""Map input preparation shared by training and deployed inference."""

import numpy as np

from path_meanflow.config import MAP_RESOLUTION, SAFETY_COST_CONFIG


MASK_NOISE_SEED_OFFSET = 7_919
MASK_NOISE_STD = 0.25


def forest_checkpoint_normals(world_normals):
    """Encode measured world normals like the forest training rasters."""
    return np.asarray(world_normals, dtype=np.float32) * np.array([-1, -1, 1], dtype=np.float32)


def build_masked_normal_input(normals, mask, seed=None, noise_std=MASK_NOISE_STD):
    """Build normal_x/normal_y/normal_z/mask, matching training noise."""
    normals = np.asarray(normals, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    if normals.ndim != 3 or normals.shape[-1] != 3:
        raise ValueError(f"normals 应为 (H,W,3)，实际为 {normals.shape}")
    if mask.shape != normals.shape[:2]:
        raise ValueError(f"mask 应为 {normals.shape[:2]}，实际为 {mask.shape}")
    mask = (mask > 0.5).astype(np.float32)
    if noise_std <= 0.0:
        raise ValueError("noise_std 必须为正数")
    rng = np.random.default_rng(None if seed is None else np.uint64(seed))
    gaussian = rng.normal(0.0, float(noise_std), size=normals.shape).astype(np.float32)
    masked_normals = np.where(mask[..., None] > 0.5, normals, gaussian)
    return np.concatenate([masked_normals, mask[..., None]], axis=-1)


def erode_mask_for_vehicle(
    mask,
    *,
    vehicle_radius_meters=SAFETY_COST_CONFIG.vehicle_radius_meters,
    resolution=MAP_RESOLUTION,
):
    """Convert observed free space into the existing vehicle-center mask."""
    from scipy.ndimage import binary_erosion

    mask = np.asarray(mask, dtype=np.float32) > 0.5
    radius_pixels = int(np.ceil(float(vehicle_radius_meters) / float(resolution)))
    if radius_pixels <= 0:
        return mask.astype(np.float32)
    yy, xx = np.mgrid[-radius_pixels:radius_pixels + 1, -radius_pixels:radius_pixels + 1]
    footprint = np.square(xx) + np.square(yy) <= radius_pixels**2
    eroded = binary_erosion(mask, structure=footprint, border_value=1)
    return eroded.astype(np.float32)


def normalize_mask(mask, shape, source="mask"):
    """校验唯一的输入 mask，并统一为 1=允许、0=禁止的 float32 数组。

    mask=0 可以源于地图未观测，也可以源于锥桶等实体障碍；模型不区分原因。
    """
    value = np.squeeze(np.asarray(mask))
    if value.shape != tuple(shape):
        raise ValueError(
            f"{source} 应为 {tuple(shape)}，实际为 {value.shape}"
        )
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{source} 含 NaN/Inf")
    return (value > 0.5).astype(np.float32)
