"""Offline checks for the Gazebo smoke's shared geometry and measurements."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest

from simulation.gazebo_benchmark.controller_profiles import load_config
from simulation.gazebo_benchmark.metrics import BodyPart, CollisionEnvelope, immobile, lateral_distance, summarize
from simulation.gazebo_benchmark.obstacle_spawner import (
    Obstacle,
    footprint,
    gentle_corridor,
    place_obstacles,
    sample_obstacles,
    synthesize_obstacle_pointcloud,
)
from simulation.gazebo_benchmark.planning import astar_reference
from simulation.gazebo_benchmark.scene_builder import Grid, build_scene, crop_points


START = np.array([-3.7, .1, 0.])
GOAL = np.array([3.7, .1, 0.])


@pytest.fixture
def map_grid():
    a = np.arange(60)*.2 - 5.9
    x, y = np.meshgrid(a, a)
    normal = np.array([-.08, .04, 1.])
    return Grid(a, a, 2+.08*x-.04*y, np.broadcast_to(normal/np.linalg.norm(normal), (*x.shape, 3)), .2)


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_sdf_and_sampled_surface_match_placement(map_grid, kind):
    solid, = place_obstacles(map_grid, [("solid", kind, .03, .04, .7, .7, 1.2)], START, GOAL)
    assert solid.bottom == pytest.approx(map_grid.height_at(.03, .04)-.05)
    xml = ET.fromstring(solid.sdf())
    assert xml.findtext("model/static") == "true"
    assert xml.find(f"model/link/collision/geometry/{kind}") is not None
    assert xml.find(f"model/link/visual/geometry/{kind}") is not None
    points = synthesize_obstacle_pointcloud([solid], map_grid)
    assert points.shape[1] == 3 and len(points) > 400
    side = solid.signed_distance(points[:, :2])
    assert side.max() < 1e-9
    assert np.all(np.isclose(points[:, 2], solid.top) | np.isclose(points[:, 2], solid.bottom) | np.isclose(side, 0))
    assert gentle_corridor(map_grid, ~footprint(solid, map_grid, conservative=True), START, GOAL)


@pytest.mark.parametrize("x,y,width,depth,match", [
    (-2.45, .1, .8, .8, "endpoint protection"),
    (-1.4, .1, .7, .7, "endpoint protection"),
    (5.8, .1, .7, .7, "scene boundary"),
    (0., 0., .7, 11.8, "removes the"),
])
def test_whole_shape_rejected_by_protection_boundary_or_connectivity(map_grid, x, y, width, depth, match):
    with pytest.raises(ValueError, match=match):
        place_obstacles(map_grid, [("blocked", "box", x, y, width, depth, 1.)], START, GOAL)


def test_rejection_sampling_keeps_candidate_geometry(map_grid):
    candidates = [("protected", "box", -2.45, .1, .8, .8, 1.),
                  ("valid", "cylinder", .03, .04, .7, .7, 1.2)]
    obstacle, = sample_obstacles(map_grid, iter(candidates), 1, START, GOAL)
    assert (obstacle.name, obstacle.x, obstacle.y, obstacle.width, obstacle.depth) == (
        "valid", .03, .04, .7, .7)


def test_uav_observation_segments_same_3d_surface(map_grid):
    w = np.arange(-5.98, 6, .075)
    x, y = np.meshgrid(w, w)
    pointcloud = np.column_stack([x.ravel(), y.ravel(), (2+.08*x-.04*y).ravel()])
    solid, = place_obstacles(map_grid, [("solid", "box", 0., .1, .7, .75, 1.2)], START, GOAL)
    full = build_scene(map_grid, pointcloud, [solid], START, GOAL, mode="full")
    partial = build_scene(map_grid, pointcloud, [solid], START, GOAL, survey_seed=7, scan_fraction=.64)
    assert len(partial.uav_route) > 2 and partial.observed.any() and not partial.observed.all()
    assert 0 < len(partial.points) < len(full.points)
    assert len(crop_points(partial.points, map_grid, partial.observed)) == len(partial.points)
    occupied = footprint(solid, map_grid, conservative=True)
    for scene in (full, partial):
        assert scene.synthetic_hits["solid"] > 50
        assert np.any(scene.raw_segmentation & occupied)
        assert np.all(scene.obstacle_mask[occupied])
        assert not np.any(scene.obstacle_mask & ~scene.observed)
        task = scene.planning_task(0, START, GOAL)
        assert not np.any(task.mask[occupied])
        assert np.all(task.normals[~scene.observed] == 0)
        np.testing.assert_allclose(task.normals[task.mask > 0], map_grid.normals[task.mask > 0], atol=2e-5)
        cap = astar_reference(scene, START, GOAL)
        np.testing.assert_array_equal(cap[[0, -1]], [START, GOAL])
        assert np.min(solid.signed_distance(cap[:, :2])) > .3
        encoded = scene.controller_occupancy([solid], .05)
        assert encoded.shape == (240, 240)
        assert np.array_equal(encoded == -1, ~scene.observed.repeat(4, 0).repeat(4, 1))
        origin = np.array(map_grid.bounds)[[0, 2]]
        occupied_xy = origin + (np.argwhere(encoded == 100)[:, ::-1] + .5)*.05
        assert solid.signed_distance(occupied_xy).max() < np.sqrt(2)*.025


def test_polyline_lateral_error_and_immobility():
    path = [[0, 0], [2, 0], [2, 0], [2, 2]]
    np.testing.assert_allclose(lateral_distance([[1, .4], [2.3, 1], [-.2, 0]], path), [.4, .3, .2])
    stamps = np.arange(9.)
    assert immobile(stamps, np.zeros((9, 2)), 8, .10)
    assert not immobile(stamps, np.column_stack([stamps*.02, stamps*0]), 8, .10)
    assert not immobile(stamps[:8], np.zeros((8, 2)), 8, .10)


def test_collision_obeys_solid_shape_and_actual_rollover_metrics():
    body = [BodyPart("box", (.8, .6, .3), np.zeros(3), np.eye(3))]
    obstacles = [Obstacle("solid", "cylinder", 0, 0, .05, 1., 1., 1.2)]
    envelope = CollisionEnvelope(body, obstacles)
    assert envelope.clearance([1.1, 0, .5], [0, 0, 0]) == pytest.approx(.2, abs=.002)
    assert envelope.clearance([.6, 0, .5], [0, 0, 0]) < -.25
    assert envelope.clearance([.6, 0, 2.], [0, 0, 0]) > .5
    samples = [dict(stamp_s=2., x=0., y=.3, roll=0., pitch=0., yaw=0., clearance_m=.1),
               dict(stamp_s=4., x=2., y=0., roll=np.pi/2, pitch=.2, yaw=.1, clearance_m=-.05)]
    metrics, series = summarize(samples, [[0, 0], [2, 0]], [2, 0, 0.], reason="rollover", plan_ms=2., setup_ms=10.)
    assert metrics["track_err_rmse_m"] == pytest.approx(.3/np.sqrt(2))
    assert metrics["max_tilt_deg"] == pytest.approx(90)
    assert metrics["exec_time_s"] == 2 and metrics["final_yaw_err_rad"] == pytest.approx(.1)
    assert metrics["rollover_ge90"] and metrics["severe_tilt_gt45"]
    assert metrics["collision_with_spawned_obstacle"] and not metrics["arrived"]
    assert series["time_s"] == [0., 2.]


def test_benchmark_config_preserves_paired_roles():
    config = load_config()
    assert len(config["tasks"]) == 3
    assert [len(task["obstacles"]) for task in config["tasks"]] == [0, 2, 3]
    assert config["strict_teb"]["library"] != config["cap_local"]["library"]
    assert not config["strict_teb"]["subscribes_subgrid"] and config["cap_local"]["subscribes_subgrid"]
    assert [config[key] for key in ("num_candidates", "visible_gate_points", "timeout_s", "immobility_s")] == [16, 598, 60, 8]
