"""Compare Task 05 with the original float32 rasterizer on the frozen train data."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

import dataLoader_dit as loader
import uav_mask as uav
from geometry import constrained_training
from posterior_pipeline import make_partial_dataset
from map_config import MAP_BOUNDS, MAP_RESOLUTION

ROOT = Path(__file__).resolve().parents[1]
FOREST = ROOT / "data/forest_hab_15_9_9p1_yaw_v5_20261104"
CACHE = ROOT / "data/shared_target_cache_yaw_v5_v3/train"


def legacy_disks(grid_x, grid_y, grid_points, centers_to_render, radius_m):
    centers_to_render = np.asarray(centers_to_render, dtype=np.float32)
    dx = grid_x[..., None] - centers_to_render[None, None, :, 0]
    dy = grid_y[..., None] - centers_to_render[None, None, :, 1]
    return np.any(dx * dx + dy * dy <= float(radius_m) ** 2, axis=2)


def legacy_sample(trajectory_xy, *, spacing_m=None):
    """按固定物理间隔生成有序折线样本，端点和每个折点均保留。"""
    points = np.asarray(trajectory_xy, dtype=np.float32)[..., :2]
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        raise ValueError(f"trajectory_xy 应为 (N,2)，实际为 {points.shape}")
    if spacing_m is None:
        spacing_m = 0.5 * MAP_RESOLUTION
    if float(spacing_m) <= 0.0:
        raise ValueError("spacing_m 必须为正数")

    dense = [points[:1]]
    for start, end in zip(points[:-1], points[1:]):
        distance = float(np.linalg.norm(end - start))
        steps = max(1, int(np.ceil(distance / float(spacing_m))))
        # 上一段的终点就是本段的起点；只追加本段的非重复采样点。
        dense.append(
            np.linspace(
                start,
                end,
                steps + 1,
                endpoint=True,
                dtype=np.float32,
            )[1:]
        )
    return np.concatenate(dense, axis=0)


def legacy_pixel(point_xy, shape, bounds, resolution):
    """Convert metric coordinates to a row/column for an explicit raster."""
    height, width = tuple(int(value) for value in shape)
    xmin, xmax, ymin, ymax = tuple(float(value) for value in bounds)
    resolution = float(resolution)
    if not np.isclose(width * resolution, xmax - xmin, atol=1e-6, rtol=0.0):
        raise ValueError("raster width, bounds, and resolution are inconsistent")
    if not np.isclose(height * resolution, ymax - ymin, atol=1e-6, rtol=0.0):
        raise ValueError("raster height, bounds, and resolution are inconsistent")
    x, y = np.asarray(point_xy, dtype=np.float32)[:2]
    col = int(np.floor((float(x) - xmin) / resolution))
    row = int(np.floor((float(y) - ymin) / resolution))
    return min(max(row, 0), height - 1), min(max(col, 0), width - 1)


def legacy_sequence(
    trajectory_xy,
    shape,
    *,
    bounds=MAP_BOUNDS,
    resolution=MAP_RESOLUTION,
):
    """返回与连续折线顺序一致的 (row, col) mask 像素序列。"""
    shape = tuple(int(value) for value in shape)
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError(f"mask shape 必须是正二维尺寸，实际为 {shape}")
    dense = legacy_sample(trajectory_xy)
    rows_cols = [
        legacy_pixel(point, shape, bounds, resolution) for point in dense
    ]
    return np.asarray(rows_cols, dtype=np.int64)


def test_disks_empty_and_boundary():
    grid_x, grid_y = uav._grid_centers((11, 11), (-5.5, 5.5, -5.5, 5.5), 1.)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64)
    for centers in (np.empty((0, 2)), [[0, 0]], [[0, 0], [1e-7, -1e-7]]):
        for radius in (0., 1., 5., np.nextafter(np.float32(5), np.float32(0))):
            args = grid_x, grid_y, points, centers, radius
            assert np.array_equal(uav._disk_union(*args), legacy_disks(*args))


def test_single_mixed_steps_and_clamping():
    for points in ([[11, -12]], [[-11, -11], [-11, -11], [-10.99, -11], [11., 12.]]):
        assert np.array_equal(loader._sample_trajectory_for_mask(points), legacy_sample(points))
        assert np.array_equal(loader._trajectory_mask_pixel_sequence(points, (100, 100)),
                              legacy_sequence(points, (100, 100)))


@pytest.mark.parametrize("args,kwargs", [
    (([], (100, 100)), {}), (([[1]], (100, 100)), {}),
    (([[0, 0]], (0, 2)), {}), (([[0, 0]], (100, 99)), {}),
    (([[0, 0]], (99, 100)), {}), (([[0, 0]], (100, 100)), {"bounds": (0, 2)}),
])
def test_invalid_raster_preserves_error(args, kwargs):
    with pytest.raises(ValueError) as old:
        legacy_sequence(*args, **kwargs)
    with pytest.raises(type(old.value)) as new:
        loader._trajectory_mask_pixel_sequence(*args, **kwargs)
    assert str(old.value) == str(new.value)


def test_invalid_spacing_preserves_error():
    with pytest.raises(ValueError, match="spacing_m 必须为正数"):
        loader._sample_trajectory_for_mask([[1, 0]], spacing_m=0.)


def train_data(source):
    dataset, _ = make_partial_dataset(
        str(FOREST), "train", mask_source=source, p_mask=.5, mask_seed=20260821,
        dynamic_mask_noise=False, vehicle_radius_meters=.2, constrained_target_cache=CACHE,
    )
    return dataset


@pytest.fixture
def no_refits(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Unexpected train target cache miss")
    monkeypatch.setattr(constrained_training, "fit_constrained_path", fail)


@pytest.mark.parametrize("source", ["uav", "uav_forest"])
def test_100_real_training_masks_and_pixel_sequences(source, no_refits, monkeypatch):
    dataset = train_data(source)
    original = uav.generate_uav_observation_layers
    observed_cases = []

    def compare_layers(shape, trajectory, seed, **options):
        sampled = loader._sample_trajectory_for_mask(trajectory)
        assert np.array_equal(sampled, legacy_sample(trajectory))
        raster_options = {key: options[key] for key in ("bounds", "resolution")}
        assert np.array_equal(loader._trajectory_mask_pixel_sequence(trajectory, shape, **raster_options),
                              legacy_sequence(trajectory, shape, **raster_options))
        result = original(shape, trajectory, seed, **options)
        with patch.object(uav, "_disk_union", legacy_disks):
            reference = original(shape, trajectory, seed, **options)
        assert all(np.array_equal(a, b) for a, b in zip(result[:2], reference[:2]))
        assert result[2] == reference[2]
        observed_cases.append(seed)
        return result

    monkeypatch.setattr(uav, "generate_uav_observation_layers", compare_layers)
    # Spread the 100 trajectories across the forest and exercise two variants of each.
    indices = np.linspace(0, len(dataset)-1, 110, dtype=int)
    tasks = 0
    for index in indices:
        before = len(observed_cases)
        dataset.get_item(int(index), mask_variant=0)
        if len(observed_cases) > before:
            dataset.get_item(int(index), mask_variant=1)
            tasks += 1
            if tasks == 100:
                break
    assert tasks == 100 and len(set(observed_cases)) == 200


def test_40_real_get_item_benchmark(no_refits, capsys):
    def measure():
        dataset = train_data("uav")
        start = perf_counter()
        for index in range(40):
            dataset.get_item(index, mask_variant=0)
        ms = (perf_counter() - start) * 1000 / 40
        assert dataset._constrained_target_cache.hits == 40
        return ms

    with (patch.object(uav, "_disk_union", legacy_disks),
          patch.object(loader, "_trajectory_mask_pixel_sequence", legacy_sequence),
          patch.object(loader, "_sample_trajectory_for_mask", legacy_sample)):
        before = measure()
    after = measure()
    with capsys.disabled():
        print(f"\n40 paired train get_item: before={before:.6f} after={after:.6f} ms/sample")
    assert after < 45.
