"""Run native T-Hybrid A* with a visible map and optional geometric smoothing.

Canonical observations use the standalone search binary. Historical evaluation
recipes retain the original ROS entry point.
"""

from __future__ import annotations

import atexit
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from baselines.common import grid_to_world
from path_meanflow.config import MAP_CONFIG, MAP_RESOLUTION, SAFETY_COST_CONFIG
from path_meanflow.perception.raster_inputs import forest_checkpoint_normals

REPO = Path(__file__).resolve().parents[1]
CATKIN_WS = REPO / "baselines" / "t_hybrid_ws"
DEVEL_SETUP = CATKIN_WS / "devel" / "setup.bash"
BASE_RUNTIME_DIR = CATKIN_WS / "runtime"
CLIENT = REPO / "baselines" / "t_hybrid_ros" / "plan_once.py"
CLI = REPO / "baselines" / "t_hybrid_cli" / "build" / "t_hybrid_plan"
ROS_PYTHON = "/usr/bin/python3"
NOETIC_SETUP = "/opt/ros/noetic/setup.bash"

_LAUNCH_PROC: Optional[subprocess.Popen] = None
_TIMING_PATTERN = re.compile(r"TIMING\s+planner_compute_s=(?P<planner>[0-9.eE+-]+)")

# Matches baselines/t_hybrid_cli/include/constants.h
CELL_SIZE = float(MAP_RESOLUTION)
MAP_LENGTH = float(MAP_CONFIG.size_meters)


def world_to_thybrid(x: float, y: float) -> Tuple[float, float]:
    origin_x, origin_y = MAP_CONFIG.origin_xy
    return float(x) - float(origin_x), float(y) - float(origin_y)


def thybrid_to_world(x: float, y: float) -> Tuple[float, float]:
    origin_x, origin_y = MAP_CONFIG.origin_xy
    return float(x) + float(origin_x), float(y) + float(origin_y)


def _voxel_id(col: int, row: int, volnum: int) -> int:
    return int(col + row * volnum)


def _roughness(elevation: np.ndarray, normals: np.ndarray, row: int, col: int) -> float:
    height, width = elevation.shape
    normal = np.asarray(normals[row, col], dtype=np.float64)
    if not np.all(np.isfinite(normal)) or float(np.linalg.norm(normal)) < 1e-6:
        return 1.0
    x0, y0 = grid_to_world(row, col)
    z0 = float(elevation[row, col])
    distances = []
    for drow in (-1, 0, 1):
        for dcol in (-1, 0, 1):
            rr = row + drow
            cc = col + dcol
            if rr < 0 or cc < 0 or rr >= height or cc >= width:
                continue
            x, y = grid_to_world(rr, cc)
            z = float(elevation[rr, cc])
            if not np.isfinite(z):
                continue
            distances.append(
                abs(
                    normal[0] * (x - x0)
                    + normal[1] * (y - y0)
                    + normal[2] * (z - z0)
                )
            )
    if not distances:
        return 1.0
    return float(np.mean(distances))


def write_occupancy(path: Path, occupancy: np.ndarray) -> None:
    occupied = np.asarray(occupancy, dtype=bool)
    height, width = occupied.shape
    lines = [f"{width} {height}"]
    for row in range(height):
        lines.append(" ".join("1" if occupied[row, col] else "0" for col in range(width)))
    path.write_text("\n".join(lines) + "\n")


def write_terrain(
    path: Path,
    occupancy: np.ndarray,
    elevation: np.ndarray,
    normals: np.ndarray,
) -> None:
    occupied = np.asarray(occupancy, dtype=bool)
    height, width = occupied.shape
    volnum = int(round(MAP_LENGTH / CELL_SIZE))
    lines = []
    for row in range(height):
        for col in range(width):
            voxel_id = _voxel_id(col, row, volnum)
            if occupied[row, col] or not np.isfinite(elevation[row, col]):
                lines.append(f"{voxel_id} 0 0 0 0 1")
                continue
            normal = np.asarray(normals[row, col], dtype=np.float64)
            norm = float(np.linalg.norm(normal))
            if not np.all(np.isfinite(normal)) or norm < 1e-6:
                lines.append(f"{voxel_id} 0 0 0 0 1")
                continue
            normal = normal / norm
            rough = _roughness(elevation, normals, row, col)
            lines.append(
                f"{voxel_id} 1 {rough:.8g} {normal[0]:.8g} {normal[1]:.8g} {normal[2]:.8g}"
            )
    path.write_text("\n".join(lines) + "\n")


def _parse_path(stdout: str) -> np.ndarray:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    found_index = next((i for i, line in enumerate(lines) if line.startswith("found")), None)
    if found_index is None:
        return np.zeros((0, 3), dtype=np.float32)
    count_parts = lines[found_index].split()
    if len(count_parts) >= 2 and count_parts[1] == "0":
        return np.zeros((0, 3), dtype=np.float32)
    points = []
    for line in lines[found_index + 1 :]:
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            x_t, y_t, yaw = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            continue
        x, y = thybrid_to_world(x_t, y_t)
        points.append((x, y, yaw))
    if not points:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _parse_timings(stdout: str) -> Dict[str, float]:
    match = _TIMING_PATTERN.search(stdout)
    if match is None:
        return {}
    return {"planner_compute_time_s": float(match.group("planner"))}


def _orient_path(path: np.ndarray, start_xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
    if path.shape[0] < 2:
        return path
    start_xy = np.asarray(start_xy, dtype=np.float64)
    goal_xy = np.asarray(goal_xy, dtype=np.float64)
    forward_error = float(
        np.linalg.norm(path[0, :2] - start_xy) + np.linalg.norm(path[-1, :2] - goal_xy)
    )
    reverse_error = float(
        np.linalg.norm(path[0, :2] - goal_xy) + np.linalg.norm(path[-1, :2] - start_xy)
    )
    return path[::-1].copy() if reverse_error < forward_error else path


def _runtime_dir() -> Path:
    port = os.environ.get("MPT_ROS_MASTER_PORT")
    return BASE_RUNTIME_DIR / (f"master_{int(port)}" if port else "default")


def _ros_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("ROS_IP", "127.0.0.1")
    env.setdefault("ROS_HOSTNAME", "localhost")
    port = env.get("MPT_ROS_MASTER_PORT")
    if port:
        env["ROS_MASTER_URI"] = f"http://localhost:{int(port)}"
    env.setdefault("ROS_HOME", str(_runtime_dir() / "ros_home"))
    return env


def _ros_command(command: str) -> str:
    parts = [f"source '{NOETIC_SETUP}'"]
    if DEVEL_SETUP.is_file():
        parts.append(f"source '{DEVEL_SETUP}'")
    parts.append(command)
    return "; ".join(parts)


def _run_ros(command: str, **kwargs) -> subprocess.CompletedProcess:
    kwargs.setdefault("env", _ros_env())
    return subprocess.run(
        ["bash", "-lc", _ros_command(command)],
        **kwargs,
    )


def _node_running() -> bool:
    proc = _run_ros("rosnode list", capture_output=True, text=True, timeout=10)
    return proc.returncode == 0 and "Thybrid_astar" in (proc.stdout or "")


def _ensure_ros_node(terrain_path: Path) -> Optional[str]:
    global _LAUNCH_PROC
    if not DEVEL_SETUP.is_file():
        return "t_hybrid_ros_not_built"
    if _node_running():
        return None
    runtime_dir = _runtime_dir()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    log_path = runtime_dir / "roslaunch.log"
    port = os.environ.get("MPT_ROS_MASTER_PORT")
    port_option = f"--port {int(port)} " if port else ""
    launch = (
        f"roslaunch {port_option}Thybrid_astar path_plan_eval.launch "
        f"terrain_data:='{terrain_path}' use_rviz:=false"
    )
    with open(log_path, "ab") as log:
        _LAUNCH_PROC = subprocess.Popen(
            ["bash", "-lc", _ros_command(launch)],
            stdout=log,
            stderr=log,
            start_new_session=True,
            env=_ros_env(),
        )
    deadline = time.time() + 40.0
    while time.time() < deadline:
        if _node_running():
            return None
        if _LAUNCH_PROC.poll() is not None:
            return f"t_hybrid_roslaunch_exit_{_LAUNCH_PROC.returncode}"
        time.sleep(0.5)
    return "t_hybrid_ros_node_timeout"


def _shutdown_ros_node() -> None:
    global _LAUNCH_PROC
    proc = _LAUNCH_PROC
    _LAUNCH_PROC = None
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5.0)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


atexit.register(_shutdown_ros_node)


def _timeout_result(info: str, timeout_s: float) -> Dict[str, Any]:
    _shutdown_ros_node()
    return {
        "found": False,
        "path": None,
        "expansions": None,
        "failure_reason": "timeout",
        "input": info,
        "planner_compute_time_s": float(timeout_s),
    }


def plan_t_hybrid(task, *, timeout_s: float = 60.0) -> Dict[str, Any]:
    if getattr(task, "observed_mask", None) is not None:
        return plan_t_hybrid_cli(task, timeout_s=timeout_s)
    info = "ros_occupancy_and_terrain_voxels"
    if task.occupancy is None or task.elevation is None or task.normals is None:
        return {
            "found": False,
            "path": None,
            "expansions": None,
            "failure_reason": "missing_map",
            "input": info,
        }
    runtime_dir = _runtime_dir()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    occ_path = runtime_dir / "occupancy.txt"
    terrain_path = runtime_dir / "terrainData.txt"
    write_occupancy(occ_path, task.occupancy)
    write_terrain(terrain_path, task.occupancy, task.elevation, task.normals)
    boot = _ensure_ros_node(terrain_path)
    if boot:
        return {
            "found": False,
            "path": None,
            "expansions": None,
            "failure_reason": boot,
            "input": info,
        }
    start_t = world_to_thybrid(float(task.start[0]), float(task.start[1]))
    goal_t = world_to_thybrid(float(task.goal[0]), float(task.goal[1]))
    client = (
        f"'{ROS_PYTHON}' '{CLIENT}' '{occ_path}' "
        f"{start_t[0]} {start_t[1]} {float(task.start[2])} "
        f"{goal_t[0]} {goal_t[1]} {float(task.goal[2])} "
        f"--resolution {CELL_SIZE} --timeout {timeout_s}"
    )
    try:
        proc = _run_ros(
            client,
            capture_output=True,
            text=True,
            timeout=timeout_s + 15.0,
        )
    except subprocess.TimeoutExpired:
        return _timeout_result(info, timeout_s)
    path = _orient_path(_parse_path(proc.stdout), task.start[:2], task.goal[:2])
    timings = _parse_timings(proc.stdout)
    if proc.returncode != 0 or path.shape[0] < 2:
        reason = "no_path"
        if proc.returncode != 0 and "found 0" not in proc.stdout:
            reason = f"t_hybrid_exit_{proc.returncode}"
        if "timeout" in (proc.stderr or ""):
            reason = "timeout"
        if reason == "timeout":
            return _timeout_result(info, timeout_s)
        result = {
            "found": False,
            "path": None,
            "expansions": None,
            "failure_reason": reason,
            "input": info,
            "stderr": (proc.stderr or "")[-500:],
        }
        result.update(timings)
        return result
    endpoint_tolerance = CELL_SIZE + 1.0e-3
    if (
        float(np.linalg.norm(path[0, :2] - task.start[:2])) > endpoint_tolerance
        or float(np.linalg.norm(path[-1, :2] - task.goal[:2])) > endpoint_tolerance
    ):
        result = {
            "found": False,
            "path": None,
            "expansions": None,
            "failure_reason": "endpoint_position_mismatch",
            "input": info,
            "stderr": (proc.stderr or "")[-500:],
        }
        result.update(timings)
        return result
    result = {
        "found": True,
        "path": path,
        "expansions": int(path.shape[0]),
        "failure_reason": None,
        "input": info,
        "stderr": (proc.stderr or "")[-300:],
        "vehicle_radius_m": SAFETY_COST_CONFIG.vehicle_radius_meters,
    }
    result.update(timings)
    return result


def plan_t_hybrid_cli(task, *, timeout_s: float = 60.0) -> Dict[str, Any]:
    info = "cli_visible_occupancy_and_terrain_voxels"
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="t_hybrid-") as directory:
        occupancy, terrain = Path(directory) / "occupancy.txt", Path(directory) / "terrain.txt"
        # The native collision lookup applies its own 0.4 m square footprint.
        canonical = getattr(task, "visible_free_mask", None) is not None
        blocked = ~task.visible_free_mask if canonical else task.occupancy
        # The stored forest convention negates XY relative to the geometric normal.
        normals = forest_checkpoint_normals(task.normals) if canonical else task.normals
        write_occupancy(occupancy, blocked)
        write_terrain(terrain, blocked, task.elevation, normals)
        setup_ms = (time.perf_counter() - started) * 1000
        start = (*world_to_thybrid(*task.start[:2]), task.start[2])
        goal = (*world_to_thybrid(*task.goal[:2]), task.goal[2])
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                [str(CLI), str(occupancy), str(terrain), *map(str, (*start, *goal))],
                capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            result = _timeout_result(info, timeout_s)
            result.update(setup_time_ms=setup_ms, query_time_ms=(time.perf_counter() - started) * 1000)
            return result
        path = _parse_path(proc.stdout)
    found = proc.returncode == 0 and len(path) >= 2 and np.isfinite(path).all()
    native_failure = re.search(r"failure=(\w+)", proc.stderr)
    reason = (native_failure[1] if native_failure else
              "no_path" if proc.returncode == 1 else f"t_hybrid_exit_{proc.returncode}")
    if found and np.any(np.linalg.norm(path[[0, -1], :2] - [task.start[:2], task.goal[:2]], axis=1)
                        > CELL_SIZE + 1e-3):
        found = False
        reason = "endpoint_position_mismatch"
    return dict(found=bool(found), path=path if found else None, expansions=None,
                failure_reason=None if found else reason,
                input=info, setup_time_ms=setup_ms, query_time_ms=(time.perf_counter() - started) * 1000)


def dubins_seeds(path, goal, is_safe):
    """Try forward analytic end shots at several distances from the goal."""
    distance_to_end = np.r_[np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)[::-1])[::-1], 0]
    used = set()
    for distance in (1.0, 2.0, 3.0, 4.0):
        cut = int(np.argmin(np.abs(distance_to_end - distance)))
        if cut in used:
            continue
        used.add(cut)
        start = path[cut]
        proc = subprocess.run(
            [str(CLI), "--dubins", *map(str, (*start, *goal, 1.0 / 1.6))],
            capture_output=True, text=True, timeout=5,
        )
        if proc.returncode != 0:
            continue
        connector = np.fromstring(proc.stdout, sep=" ").reshape(-1, 3)
        if len(connector) >= 2 and is_safe(connector[:, :2]):
            yield np.concatenate([path[:cut, :2], connector[:, :2]])


def plan_t_hybrid_smooth(task, *, timeout_s: float = 60.0) -> Dict[str, Any]:
    return smooth_t_hybrid_path(task, plan_t_hybrid_cli(task, timeout_s=timeout_s))


def smooth_t_hybrid_path(task, raw) -> Dict[str, Any]:
    from baselines.visible_spline import endpoint_turn_seed, postprocess_path

    def seeds(path, safe):
        yield from dubins_seeds(path, task.goal, safe)
        yield from endpoint_turn_seed(path, task.start, task.goal, safe)

    return postprocess_path(task, raw, seeds=seeds, fallback_to_raw=True)
