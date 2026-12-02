"""Survey visibility, obstacle clearance, and endpoint-only data isolation."""

import base64
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion, label

from path_meanflow.geometry.raster import path_pixels
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle
from path_meanflow.perception.uav_survey import (
    _configuration_connected, _survey_disk_and_rays,
    _survey_place_extra_obstacles, _survey_scan, generate_survey_layers, generate_survey_mask,
)
from path_meanflow.training.dataset import ForestDataset, trajectory_is_allowed

SHAPE = (100, 100)
BOUNDS = (-10., 10., -10., 10.)
POSES = np.array([[-7., 0., 0.], [7., 0., 0.]])
PATH = np.column_stack((np.linspace(-7, 7, 160), 1.5 * np.sin(np.linspace(0, np.pi, 160))))


def test_stage1_contains_complete_eroded_demo_and_no_extra_obstacles():
    terrain = np.zeros(SHAPE, dtype=np.float32)
    base = np.zeros(SHAPE, dtype=np.float32)
    base[76:82, 37:46] = 1
    mask, meta = generate_survey_mask(
        SHAPE, PATH, 15, elevation=terrain, base_obstacle_mask=base,
        start_pose=POSES[0], goal_pose=POSES[1], require_trajectory_clear=True,
        return_metadata=True,
    )
    assert meta["demo_mask_valid"] and meta["extra_obstacle_cell_count"] == 0
    assert trajectory_is_allowed(PATH, erode_mask_for_vehicle(mask), bounds=BOUNDS)
    if meta["accepted_type"] != "complete":
        assert 0 < meta["minimum_scans"] <= meta["scans"]


def test_stage1_conflict_is_reported_and_obstacle_is_retained():
    base = np.zeros(SHAPE, dtype=np.float32)
    midpoint = PATH[len(PATH)//2:len(PATH)//2 + 1]
    cell = path_pixels(midpoint, SHAPE, BOUNDS, .2)
    base[cell] = 1.
    mask, meta = generate_survey_mask(
        SHAPE, PATH, 15, base_obstacle_mask=base, return_metadata=True,
        start_pose=POSES[0], goal_pose=POSES[1],
    )
    assert meta["pcseg_obstacle_demo_conflict"] and not meta["demo_mask_valid"]
    assert mask[cell] == 0


def test_independent_mask_ignores_expert_points_and_conceals_hidden_obstacles():
    class UnreadableTrajectory:
        def __array__(self, *args, **kwargs):
            raise AssertionError("Independent visibility read an expert path")

    terrain = np.zeros(SHAPE, dtype=np.float32)
    terrain[50:53, 15:30] = 12.
    base = np.zeros(SHAPE, dtype=np.float32)
    base[20:26, 35:42] = 1.
    perturbation = PATH.copy()
    perturbation[1:-1, 1] += 31
    for seed in range(12):
        options = dict(elevation=terrain, base_obstacle_mask=base,
                       start_pose=POSES[0], goal_pose=POSES[1],
                       require_trajectory_clear=False, extra_obstacles="corridor_dynamic")
        observed, obstacle, meta = generate_survey_layers(SHAPE, PATH, seed, **options)
        for other_path in (perturbation, UnreadableTrajectory(), None):
            alternate, alternate_obstacle, alternate_meta = generate_survey_layers(
                SHAPE, other_path, seed, **options,
            )
            assert np.array_equal(observed, alternate)
            assert np.array_equal(obstacle, alternate_obstacle)
            assert meta == alternate_meta
        assert not (obstacle & ~observed).any()
        assert meta["config_space_connected"]
        assert _configuration_connected(observed & ~obstacle, POSES, BOUNDS, .2, .2)
        assert 2 <= meta["extra_obstacle_count"] <= 7
        assert (obstacle | ~observed)[base > .5].all()
        off, base_only, disabled = generate_survey_layers(
            SHAPE, None, seed, **dict(options, extra_obstacles="none"),
        )
        assert np.array_equal(off, observed)
        assert np.array_equal(base_only, obstacle & (base > .5))
        assert disabled["extra_obstacle_cell_count"] == 0


def test_static_layers_match_pre_upgrade_bitmap():
    shape = (40, 40)
    terrain = np.zeros(shape, np.float32)
    terrain[24:26] = 14.
    base = np.zeros(shape, bool)
    base[3:9, 6:10] = base[18:20, 16:20] = base[33:37, 28:30] = True
    observed, obstacles, meta = generate_survey_layers(
        shape, seed=3, elevation=terrain, base_obstacle_mask=base, bounds=(-4., 4., -4., 4.),
        start_pose=(-2.55, 0., 0.), goal_pose=(2.25, .25, .4), require_trajectory_clear=False,
        extra_obstacles="none",
    )
    # The pre-upgrade raster pair includes hidden terrain and both visible
    # and hidden point-cloud obstacles.
    bitmap = "eJz7/38AAQMDMykEIyrBACbq4QQyYD6AjyARfIATlAMeLAQyAAA4UaAm"
    packed = zlib.decompress(base64.b64decode(bitmap))
    assert np.packbits(np.stack((observed, obstacles))).tobytes() == packed
    assert meta["accepted_type"] == "boustrophedon" and meta["extra_obstacle_count"] == 0


@pytest.mark.parametrize("stage1", [True, False])
def test_dynamic_endpoint_clearance_spacing_corridor_and_speed(stage1):
    terrain = np.zeros(SHAPE, np.float32)
    terrain[50:53, 15:30] = 12.
    base = np.zeros(SHAPE, bool)
    base[20:26, 35:42] = True
    support = np.ones(SHAPE, bool)
    support[65:70, 61:66] = False
    options = dict(elevation=terrain, base_obstacle_mask=base, configuration_support=support,
                   start_pose=POSES[0], goal_pose=POSES[1], require_trajectory_clear=stage1)
    expert_x = np.linspace(-7., 7., 2801)
    expert = np.column_stack([expert_x, np.interp(expert_x, *PATH.T)])
    dy, dx = np.gradient(terrain, .2)
    gentle = np.degrees(np.arctan(np.hypot(dx, dy))) <= 32.
    connectivity = np.ones((3, 3), bool)
    dy, dx = np.mgrid[-3:4, -3:4] * .2

    def endpoints_connected(free, radius):
        wide = binary_erosion(free, structure=np.hypot(dx, dy) <= radius + 1e-9)
        first, last = label(wide, structure=connectivity)[0][path_pixels(POSES, SHAPE, BOUNDS, .2)]
        return bool(first and first == last)

    elapsed = 0.
    for seed in range(24):
        observed, base_only, _ = generate_survey_layers(SHAPE, PATH, seed, **options)
        tick = perf_counter()
        actual_observed, obstacles, meta = generate_survey_layers(
            SHAPE, PATH, seed, **options, extra_obstacles="safe_off_route" if stage1 else "corridor_dynamic",
        )
        elapsed += perf_counter() - tick
        np.testing.assert_array_equal(actual_observed, observed)
        extra = obstacles & ~base_only
        rows, cols = np.nonzero(extra)
        xy = np.column_stack((cols, rows)) * .2 - 9.9
        assert extra.any()
        for pose, back, forward in zip(POSES, (0., 2.2), (2.4, 1.8)):
            offset = xy - pose[:2]
            cell_gap = np.maximum(np.abs(offset) - .1, 0)
            assert (np.linalg.norm(cell_gap, axis=1) >= 1.8).all()
            assert not ((offset[:, 0] >= -back) & (offset[:, 0] <= forward) &
                        (np.abs(offset[:, 1]) <= .6)).any()
        components, count = label(extra, structure=connectivity)
        assert count == meta["extra_obstacle_count"]
        assert 1 <= count <= (9 if stage1 else 7)
        for index in range(1, count + 1):
            object_mask = components == index
            assert not object_mask[[0, -1]].any() and not object_mask[:, [0, -1]].any()
            padding = binary_dilation(object_mask, structure=connectivity)
            assert (observed & ~base_only & support)[padding].all()
            assert not (padding & extra & ~object_mask).any()
        radius = meta["extra_obstacle_corridor_radius_m"]
        check_gentle = meta["extra_obstacle_gentle_checked"]
        baseline = observed & ~base_only & support
        assert (check_gentle, radius) == next(
            (check, width) for check in (True, False) for width in (.50, .40, .30, .20)
            if endpoints_connected(baseline & gentle if check else baseline, width)
        )
        free = actual_observed & ~obstacles & support
        assert endpoints_connected(free & gentle if check_gentle else free, radius)
        if stage1:
            # Distance to cell squares, with a margin for the gap between expert samples.
            gaps = np.maximum(np.abs(xy[:, None] - expert[None]) - .1, 0)
            assert (np.linalg.norm(gaps, axis=2) >= .554).all()
            assert meta["demo_mask_valid"]
    assert elapsed / 24 < .012


class _MidpointDiskRng:
    def integers(self, low, high):
        return low

    def random(self):
        return .5  # Corridor center and the disk shape.

    def uniform(self, low, high):
        return (low + high) / 2


@pytest.mark.parametrize("blocked", [None, (50, 52), (50, 53)])
def test_whole_object_is_rejected_if_disk_or_its_padding_is_blocked(blocked):
    free = np.ones(SHAPE, bool)
    support = free.copy()
    if blocked is not None:
        free[blocked] = False
    extra, placed, radius, gentle = _survey_place_extra_obstacles(
        free, support, None, None, None, POSES, np.array([[1., 0.], [1., 0.]]),
        _MidpointDiskRng(), BOUNDS, .2, .2,
    )
    rows, cols = np.indices(SHAPE)
    disk = np.hypot(rows - 50, cols - 50) * .2 <= .465
    assert radius == .5 and not gentle
    np.testing.assert_array_equal(extra, disk if blocked is None else np.zeros(SHAPE, bool))
    assert placed == int(blocked is None)


def test_wide_gentle_corridor_cannot_be_traded_for_a_steep_detour():
    free = np.ones(SHAPE, bool)
    yy = np.arange(SHAPE[0]) * .2 - 9.9
    xx = np.arange(SHAPE[1]) * .2 - 9.9
    terrain = np.broadcast_to(np.maximum(np.abs(yy[:, None]) - .7, 0) * np.tan(np.deg2rad(70)), SHAPE)
    args = (None, None, POSES, np.array([[1., 0.], [1., 0.]]), _MidpointDiskRng(), BOUNDS, .2, .2)
    extra, placed, radius, gentle = _survey_place_extra_obstacles(free, free, terrain, *args)
    assert radius == .5 and gentle
    assert placed == 0 and not extra.any()

    # A steep band across the entire route leaves the geometric fallback.
    terrain = np.broadcast_to(np.clip(xx, -.7, .7) * np.tan(np.deg2rad(70)), SHAPE)
    extra, placed, radius, gentle = _survey_place_extra_obstacles(free, free, terrain, *args)
    assert radius == .5 and not gentle
    assert placed == 1 and extra.any()


def test_viewshed_blocks_cells_behind_a_tall_ridge():
    terrain = np.zeros(SHAPE, dtype=np.float32)
    terrain[:, 54] = 12.
    visible = np.zeros(SHAPE, dtype=bool)
    rays = _survey_disk_and_rays(3.6, .2, SHAPE[1])
    _survey_scan(visible, terrain, 50, 50, *rays)
    assert visible[50, 52] and visible[50, 54]
    assert not visible[50, 56]
    visible.fill(False)
    _survey_scan(visible, None, 50, 50, *rays)
    assert visible[50, 56]


def test_endpoint_dataset_does_not_open_expert_pickles(monkeypatch):
    original = Path.open

    def endpoint_only(path, *args, **kwargs):
        if path.match("path_*.p"):
            raise AssertionError(f"Opened an expert path: {path}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", endpoint_only)
    for split in ("train", "val"):
        data = ForestDataset("data/datasets/forest_20m_pcseg", split, environments=["env000000"],
                             extra_obstacles="corridor_dynamic", p_mask=1., mask_seed=20260821)
        item = data.get_item(0, return_mask_metadata=True)
        assert "path_coordinates" not in item and "cost_map" in item
        assert item["mask_metadata"]["extra_obstacle_count"] > 0
