"""Batch 2A adapters on small synthetic scenes and the local Scout config."""

from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from baselines.common import (
    PlanningTask, evaluate_xy_path, make_task, observe_grid, wrap_angle, yaw_and_curvature_from_xy,
)
from baselines import t_hybrid
from baselines.uneven import _runtime_inputs
from baselines.visible_spline import VisibleClearance
from path_meanflow.config import MAP_CONFIG
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle
from simulation.gazebo_benchmark.controller_profiles import (
    CAP_REFERENCE, controller_parameters, load_config,
)


def _flat_scene():
    shape = MAP_CONFIG.map_shape
    return np.zeros(shape, dtype=np.float32), np.broadcast_to([0., 0., 1.], (*shape, 3))


def _spline_case():
    x = np.linspace(-4, 4, 41)
    y = 0.6 * np.sin(np.pi * (x + 4) / 8) ** 2
    zigzag = np.column_stack((x, y + 0.07 * (-1.) ** np.arange(len(x))))
    start, goal = np.array([-4., 0., 0.]), np.array([4., 0., 0.])
    obstacle = np.zeros(MAP_CONFIG.map_shape, dtype=bool)
    obstacle[47:51, 49:51] = True
    mask = erode_mask_for_vehicle(~obstacle)
    return zigzag, start, goal, obstacle, mask


def test_t_hybrid_smooth_reduces_curvature_without_visible_penetration(monkeypatch):
    zigzag, start, goal, obstacle, mask = _spline_case()
    raw_path = np.column_stack((zigzag, np.zeros(len(zigzag))))
    raw = {"found": True, "path": raw_path, "query_time_ms": 7.0}
    monkeypatch.setattr(t_hybrid, "plan_t_hybrid_cli", lambda *args, **kwargs: raw)
    monkeypatch.setattr(t_hybrid, "dubins_seeds", lambda *args: iter(()))
    task = SimpleNamespace(start=start, goal=goal, visible_obstacle_mask=obstacle, mask=mask)
    planned = t_hybrid.plan_t_hybrid_smooth(task)
    peak = np.max(np.abs(planned["curvature_audit"]))
    assert peak <= 1.6
    assert peak < np.max(np.abs(yaw_and_curvature_from_xy(zigzag)[1]))
    assert abs(wrap_angle(planned["endpoint_tangent_yaw"][-1] - goal[2])) < 1e-7
    assert VisibleClearance(obstacle, mask).safe(planned["path"][:, :2])
    assert planned["query_time_ms"] == pytest.approx(7 + planned["smooth_time_ms"])


def test_t_hybrid_native_dubins_shot_locks_goal_pose():
    if not t_hybrid.CLI.is_file():
        pytest.skip("Native T-Hybrid CLI is a local build")
    start, goal = np.array([0., 0., 0.]), np.array([1.5, 0.8, np.pi / 2])
    shot = subprocess.check_output(
        [str(t_hybrid.CLI), "--dubins", *map(str, (*start, *goal, 0.625))], text=True,
    )
    states = np.fromstring(shot, sep=" ").reshape(-1, 3)
    np.testing.assert_allclose(states[[0, -1]], [start, goal], atol=1e-10)
    step = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1)
    yaw_change = np.abs(wrap_angle(np.diff(states[:, 2])))
    assert np.max(yaw_change / step) <= 1.601


def test_neural_spline_locks_both_endpoint_positions_and_tangents(monkeypatch):
    from baselines import neural_astar

    zigzag, start, goal, obstacle, mask = _spline_case()
    start[2], goal[2] = 0.22, -0.4
    monkeypatch.setattr(neural_astar, "plan_neural_astar", lambda *a, **k: {
        "found": True, "path": zigzag, "query_time_ms": 1.0,
    })
    task = SimpleNamespace(start=start, goal=goal, visible_obstacle_mask=obstacle, mask=mask)
    spline = neural_astar.plan_neural_astar_spline(task, checkpoint=Path("unused.pth"))
    assert spline["path"].shape == (200, 3)
    assert spline["curvature_audit"].shape == (1001,)
    np.testing.assert_allclose(spline["path"][[0, -1], :2], [start[:2], goal[:2]], atol=1e-9)
    np.testing.assert_allclose(wrap_angle(spline["endpoint_tangent_yaw"] - [start[2], goal[2]]), 0, atol=1e-9)


def test_visible_clearance_respects_auditor_map_inset():
    obstacle = np.zeros(MAP_CONFIG.map_shape, dtype=bool)
    clearance = VisibleClearance(obstacle, ~obstacle)
    assert clearance.safe(np.array([[9.75, 0.]]))
    assert not clearance.safe(np.array([[9.825, 0.]]))


def test_uneven_omits_unknown_and_visible_obstacles(monkeypatch, tmp_path):
    height, normals = _flat_scene()
    height[:, :50] = 11
    pcseg = np.zeros_like(height, dtype=bool)
    pcseg[46:51, 69:72] = True
    pcseg[28:30, 19:21] = True
    dynamic = np.zeros_like(pcseg)
    dynamic[58:61, 71:75] = True
    observed = np.ones_like(pcseg)
    observed[:, :50] = False

    def survey(*args, **kwargs):
        assert kwargs["extra_obstacles"] == "corridor_dynamic"
        assert kwargs["require_trajectory_clear"] is False
        assert len(args) == 1
        return observed, pcseg & observed | dynamic, {}

    monkeypatch.setattr("baselines.common.generate_survey_layers", survey)
    start, goal = np.array([1., -2., 0.]), np.array([8., 2., 0.])
    seen, obstacle, free, visible_normals, visible_height, _ = observe_grid(
        height, normals, np.ones_like(observed), pcseg, start, goal, mode="dynamic_partial", seed=7,
    )
    mask = erode_mask_for_vehicle(free)
    task = PlanningTask("example", 1, start, goal, None, visible_height, visible_normals,
                        mask, mask < 0.5, None, {}, observed_mask=seen, visible_obstacle_mask=obstacle,
                        visible_free_mask=free, visible_normals=visible_normals, visible_elevation=visible_height)
    pcd, _, fraction = _runtime_inputs(task, mask_mode="dynamic_partial", mask_seed=7, p_mask=1.,
                                       directory=tmp_path)
    xyz = np.loadtxt(pcd, skiprows=11)
    cell = np.floor((xyz[:, :2] - MAP_CONFIG.origin_xy) / MAP_CONFIG.resolution).astype(int)
    assert np.all(mask[cell[:, 1], cell[:, 0]] > 0.5)
    assert not obstacle[28:30, 19:21].any()
    assert obstacle[58:61, 71:75].all() and obstacle[46:51, 69:72].all()
    assert np.all(xyz[:, 0] >= 0) and np.all(xyz[:, 2] == 0) and fraction == 0.5
    assert np.isnan(visible_height[:, :50]).all() and not visible_normals[:, :50].any()


def test_cap_parameter_scope_matches_scout():
    config = load_config()
    calib = config["cap_local"]["calibration"]
    assert config["cap_local"]["subscribes_subgrid"]
    assert config["cap_local"]["library"] == "/home/sdu/yrf/devel/lib/libteb_local_planner.so"
    assert config["cap_local"]["core"] == {
        "robot_max_edge": 12, "robot_min_edge": 9, "weight_viapoint": 3.2,
    }
    assert 1.0 <= calib["global_plan_viapoint_sep"] <= 1.5
    if not (CAP_REFERENCE / "frozen_move_base_parameters.json").is_file():
        pytest.skip("Task 15A active CAP reference is machine-local")
    cap = controller_parameters(config, "cap_local")
    strict = controller_parameters(config, "strict_v2")
    teb = cap["TebLocalPlannerROS"]
    assert teb["max_vel_theta"] == 1.0 and teb["acc_lim_theta"] == 0.6
    assert teb["footprint_model"] == strict["TebLocalPlannerROS"]["footprint_model"]
    assert teb["footprint_model"]["vertices"] == cap["local_costmap"]["footprint"]
    assert teb["xy_goal_tolerance"] == teb["yaw_goal_tolerance"] == 0.35


def test_physical_and_visible_collision_have_separate_denominators():
    height, normals = _flat_scene()
    start = np.array([-5., 0.1, 0.])
    goal = np.array([5., 0.1, 0.])
    physical = np.ones_like(height)
    physical[50, 50] = 0
    visible = np.ones_like(height)
    trajectory = np.linspace(start, goal, 200)
    stability = np.full((MAP_CONFIG.cost_map_info()["size"][2], *height.shape), 0.3, dtype=np.float32)
    task = PlanningTask("flat", 1, start, goal, None, height, normals, visible,
                        visible < .5, stability, {}, physical_center_mask=physical)
    result = evaluate_xy_path(trajectory, task, curvature=np.zeros(200), curvature_audit=np.zeros(1001))
    assert result["forb_ok"] and not result["clear_ok"]
    assert result["stab_ok"] and result["stab_margin_015_ok"] and result["yaw_ok"]
    assert result["curv_1p6_ok"] and result["curv_2p1_ok"]
    assert not result["strict_1p6_ok"] and not result["strict_2p1_ok"]


def test_dynamic_uses_only_endpoint_manifest_and_hides_audit_inputs(monkeypatch):
    elevation, normals = _flat_scene()
    shape = elevation.shape
    pcseg = np.zeros(shape, dtype=bool)
    pcseg[20:22, 19:21] = True
    start, goal = np.array([-4., 1., 0.]), np.array([4., 1., 0.])
    private_stability = object()
    monkeypatch.setattr("baselines.common.load_environment", lambda *a, **k: dict(
        environment="env000000", elevation=elevation, normals=normals, valid_mask=None,
        map_mask=None, obstacle_mask=pcseg, bounds=MAP_CONFIG.bounds,
        resolution=MAP_CONFIG.resolution, cost_map=private_stability,
    ))
    monkeypatch.setattr("baselines.common.development_endpoints", lambda *a: {
        ("env000000", 1): (start, goal),
    })

    def read_expert(*args):
        pytest.fail("Dynamic observation read a demonstration")

    monkeypatch.setattr("baselines.common.load_expert_path", read_expert)
    task = make_task(Path("val/env000000"), 1, mask_mode="dynamic_partial", mask_seed=20260821)
    repeated = make_task(Path("val/env000000"), 1, mask_mode="dynamic_partial", mask_seed=20260821)
    for field in ("observed_mask", "visible_obstacle_mask", "visible_free_mask",
                  "visible_normals", "visible_elevation", "start", "goal"):
        np.testing.assert_array_equal(getattr(task, field), getattr(repeated, field))
    assert task.cost_map is private_stability
    view = task.planner_view()
    assert view.cost_map is None and view.physical_center_mask is None and view.expert_path is None
