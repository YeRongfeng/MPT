import ast
import base64
import builtins
import importlib.util
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import zlib

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion, label

from dataLoader_dit import UnevenPathDataLoader, trajectory_is_allowed
from geometry.constrained_training import RejectedTarget
from geometry.pointcloud_segmentation import (
    OBSTACLE_SEGMENTATION_SEMANTICS,
    segment_pointcloud_obstacles,
)
from path_inputs import erode_mask_for_vehicle
from posterior_pipeline import _extra_obstacles_enabled, _pcseg_mask_metadata
from tools.data.build_pcseg_forest_dataset import OUTPUT
from train_flow import build_parser
from uav_mask import (
    _configuration_connected,
    _path_pixels,
    _v3_disk_and_rays,
    _v3_place_extra_obstacles,
    _v3_scan,
    generate_uav_v3_observation_layers,
    generate_uav_v3_observation_mask,
)


SHAPE = (100, 100)
BOUNDS = (-10., 10., -10., 10.)
POSES = np.array([[-7., 0., 0.], [7., 0., 0.]])
PATH = np.column_stack((np.linspace(-7, 7, 160), 1.5 * np.sin(np.linspace(0, np.pi, 160))))


def _pointcloud():
    grid = np.arange(-12.8, 13., .16)
    ground = np.column_stack((np.tile(grid, len(grid)), np.repeat(grid, len(grid)),
                              np.zeros(len(grid)**2)))
    bx, by = np.meshgrid(np.linspace(-.7, .7, 24), np.linspace(-.5, .5, 16))
    box = np.column_stack((bx.ravel() + 3, by.ravel() - 2, np.full(bx.size, .85)))
    angle = np.linspace(0, 2*np.pi, 30, endpoint=False)
    rr, th = np.meshgrid(np.linspace(0, .23, 15), angle)
    cone = np.column_stack((rr.ravel()*np.cos(th).ravel() - 3,
                            rr.ravel()*np.sin(th).ravel() + 2, .65*(1-rr.ravel()/.23)))
    rr, th = np.meshgrid(np.linspace(0, .45, 18), angle)
    rock = np.column_stack((rr.ravel()*np.cos(th).ravel() + 3,
                            rr.ravel()*np.sin(th).ravel() + 4,
                            .40 * np.sqrt(np.maximum(0, 1 - (rr.ravel()/.45)**2))))
    tree = np.array([[-5., -4., 5.], [-4.2, -4., 7.]])
    return np.concatenate((ground, box, cone, rock, tree)), (box, cone, rock, tree)


def test_pcseg_detects_box_cone_rock_and_sparse_tree():
    xyz, objects = _pointcloud()
    bottom_outlier = np.array([[0., 0., -250.]])
    result = segment_pointcloud_obstacles(np.vstack([xyz, bottom_outlier]))
    assert result["metadata"]["semantics"] == OBSTACLE_SEGMENTATION_SEMANTICS
    mask = result["obstacle_mask"]
    assert mask.shape == SHAPE and mask.dtype == np.float32
    assert result["hag"].dtype == np.float32
    assert np.array_equal(result["free_mask"], 1. - mask)
    for obj in objects:
        center = obj[np.argmax(obj[:, 2]), :2]
        assert mask[_path_pixels(center[None], SHAPE, BOUNDS, .2)].all()
    assert result["is_obstacle_point"][-3:-1].all()
    assert not result["is_obstacle_point"][-1]
    assert mask.mean() < .03


def test_stage1_contains_complete_eroded_demo_and_no_extra_obstacles():
    terrain = np.zeros(SHAPE, dtype=np.float32)
    base = np.zeros(SHAPE, dtype=np.float32)
    base[76:82, 37:46] = 1
    mask, meta = generate_uav_v3_observation_mask(
        SHAPE, PATH, 15, elevation=terrain, base_obstacle_mask=base,
        start_pose=POSES[0], goal_pose=POSES[1], require_trajectory_clear=True,
        return_metadata=True,
    )
    assert meta["demo_mask_valid"] and meta["extra_obstacle_cell_count"] == 0
    assert trajectory_is_allowed(PATH, erode_mask_for_vehicle(mask))
    if meta["accepted_type"] != "complete":
        assert 0 < meta["minimum_scans"] <= meta["scans"]


def test_stage1_conflict_is_reported_and_obstacle_is_retained():
    base = np.zeros(SHAPE, dtype=np.float32)
    midpoint = PATH[len(PATH)//2:len(PATH)//2 + 1]
    cell = _path_pixels(midpoint, SHAPE, BOUNDS, .2)
    base[cell] = 1.
    mask, meta = generate_uav_v3_observation_mask(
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
                       require_trajectory_clear=False, enable_extra_obstacles=True)
        observed, obstacle, meta = generate_uav_v3_observation_layers(SHAPE, PATH, seed, **options)
        for other_path in (perturbation, UnreadableTrajectory(), None):
            alternate, alternate_obstacle, alternate_meta = generate_uav_v3_observation_layers(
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
        off, base_only, disabled = generate_uav_v3_observation_layers(
            SHAPE, None, seed, **dict(options, enable_extra_obstacles=False),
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
    observed, obstacles, meta = generate_uav_v3_observation_layers(
        shape, seed=3, elevation=terrain, base_obstacle_mask=base, bounds=(-4., 4., -4., 4.),
        start_pose=(-2.55, 0., 0.), goal_pose=(2.25, .25, .4), require_trajectory_clear=False,
        enable_extra_obstacles=False,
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
        first, last = label(wide, structure=connectivity)[0][_path_pixels(POSES, SHAPE, BOUNDS, .2)]
        return bool(first and first == last)

    elapsed = 0.
    for seed in range(24):
        observed, base_only, _ = generate_uav_v3_observation_layers(SHAPE, PATH, seed, **options)
        tick = perf_counter()
        actual_observed, obstacles, meta = generate_uav_v3_observation_layers(
            SHAPE, PATH, seed, **options, enable_extra_obstacles=True,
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
    extra, placed, radius, gentle = _v3_place_extra_obstacles(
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
    extra, placed, radius, gentle = _v3_place_extra_obstacles(free, free, terrain, *args)
    assert radius == .5 and gentle
    assert placed == 0 and not extra.any()

    # A steep band across the entire route leaves the geometric fallback.
    terrain = np.broadcast_to(np.clip(xx, -.7, .7) * np.tan(np.deg2rad(70)), SHAPE)
    extra, placed, radius, gentle = _v3_place_extra_obstacles(free, free, terrain, *args)
    assert radius == .5 and not gentle
    assert placed == 1 and extra.any()


def test_viewshed_blocks_cells_behind_a_tall_ridge():
    terrain = np.zeros(SHAPE, dtype=np.float32)
    terrain[:, 54] = 12.
    visible = np.zeros(SHAPE, dtype=bool)
    rays = _v3_disk_and_rays(3.6, .2, SHAPE[1])
    _v3_scan(visible, terrain, 50, 50, *rays)
    assert visible[50, 52] and visible[50, 54]
    assert not visible[50, 56]
    visible.fill(False)
    _v3_scan(visible, None, 50, 50, *rays)
    assert visible[50, 56]


def test_flag_defaults_and_explicit_overrides():
    parse = build_parser().parse_args
    off = parse(["--mask_source", "uav_v3", "--no_enable_extra_obstacles"])
    on = parse(["--mask_source", "uav_v3", "--enable_extra_obstacles"])
    default = parse(["--mask_source", "uav_v3"])
    assert not _extra_obstacles_enabled(default)
    assert _extra_obstacles_enabled(default, stage2=True)
    assert not _extra_obstacles_enabled(off, stage2=True)
    assert _extra_obstacles_enabled(on)
    assert _pcseg_mask_metadata(on)["obstacle_segmentation_semantics"] == OBSTACLE_SEGMENTATION_SEMANTICS


def test_derived_dataset_loads_without_expert_reads_in_independent_modes():
    if not OUTPUT.exists():
        pytest.skip("the optional 200-environment derived forest is not installed")
    original_open = builtins.open

    def task_only_open(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).match("path_*.p"):
            raise AssertionError(f"opened historical expert trajectory {file}")
        return original_open(file, *args, **kwargs)

    for split in ("train", "val"):
        with patch("builtins.open", task_only_open):
            data = UnevenPathDataLoader(
                ["env000000"], str(OUTPUT / split), mask_source="uav_v3",
                mask_mode="stage2_independent", partial_observation=True, include_mask=True,
                compute_stability_map=True, use_precomputed_stability=True,
                enable_extra_obstacles=True, p_mask=1.0,
            )
            item = data.get_item(0, return_mask_metadata=True)
        assert "trajectory" not in item and "cost_map" in item
        assert item["mask_metadata"]["enable_extra_obstacles"] is True

    data = UnevenPathDataLoader(
        ["env000000"], str(OUTPUT / "train"), mask_source="uav_v3",
        partial_observation=True, include_mask=True, encode_path_coordinates=True,
    )
    item = data.get_item(0, return_mask_metadata=True)
    assert not isinstance(item, RejectedTarget)
    assert item["mask_metadata"]["enable_extra_obstacles"] is False
    assert trajectory_is_allowed(item["dense_target_trajectory"], item["mask"], bounds=(-12, 12, -12, 12))


def test_generator_map_write_hook_keeps_tensor_and_supports_optional_module(tmp_path):
    generator = Path("/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/terrain_dataset_generator.py")
    if not generator.exists():
        pytest.skip("the external ROS terrain generator is not installed")
    from functools import lru_cache
    import json
    import os
    import tempfile

    ros = SimpleNamespace(logwarn=lambda *_: None)
    scope = dict(importlib=importlib, lru_cache=lru_cache, os=os, np=np, rospy=ros,
                 json=json, tempfile=tempfile)
    tree = ast.parse(generator.read_text())
    helpers = {"load_pointcloud_segmenter", "add_pointcloud_obstacle_layers",
               "save_task_endpoint_record"}
    code = ast.Module(body=[node for node in tree.body if getattr(node, "name", "") in helpers],
                      type_ignores=[])
    exec(compile(code, str(generator), "exec"), scope)
    tensor = np.arange(100*100*4, dtype=np.float32).reshape(100, 100, 4)
    before = tensor.tobytes()
    data = {"tensor": tensor, "bounds": BOUNDS, "resolution": .2}
    xyz, _ = _pointcloud()
    scope["add_pointcloud_obstacle_layers"](data, SimpleNamespace(points=xyz), "synthetic.pcd")
    assert tensor.tobytes() == before and data["obstacle_mask"].any()
    assert data["obstacle_segmentation"]["source_file"] == "synthetic.pcd"
    scope["save_task_endpoint_record"](tmp_path, 2, POSES)
    scope["save_task_endpoint_record"](tmp_path, 5, POSES)
    assert set(json.loads((tmp_path / "task_endpoints.json").read_text())) == {"2", "5"}
    with patch.dict(os.environ, {"MPT_REPO_ROOT": str(tmp_path)}):
        scope["load_pointcloud_segmenter"].cache_clear()
        scope["add_pointcloud_obstacle_layers"](dict(tensor=tensor, bounds=BOUNDS, resolution=.2),
                                                 SimpleNamespace(points=xyz), None)
    assert tensor.tobytes() == before
