"""Run the Uneven Planner ROS chain on one shared evaluation task."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from baselines.export_elevation_pcd import elevation_to_dense_xyz, write_pcd
from path_meanflow.config import MAP_CONFIG, MAP_RESOLUTION


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO / "baselines" / "uneven_planner_ws"
RUNTIME = REPO / "baselines" / "evaluation_results" / "uneven_runtime"
LAUNCH = "uneven_baseline_cli plan_once.launch"
TIMING_PATTERN = re.compile(
    r"TIMING\s+map_setup_s=(?P<map>[0-9.eE+-]+)\s+"
    r"planner_compute_s=(?P<planner>[0-9.eE+-]+)"
)


def _runtime_inputs(
    task,
    *,
    mask_mode: str,
    mask_seed: int,
    p_mask: float,
    shared_cache_key: str | None = None,
    directory: Path | None = None,
) -> Tuple[Path, Path, float]:
    if getattr(task, "observed_mask", None) is not None:
        if directory is None:
            raise ValueError("Canonical Uneven inputs require a per-query directory")
        pcd_path, map_path = directory / "visible.pcd", directory / "visible.map"
        points = elevation_to_dense_xyz(task.visible_elevation, task.observed_mask, point_spacing=0.05)
        # Retain measured heights only at allowed vehicle centers. Missing returns
        # become occupied in the native SO(2) map through its support threshold.
        cells = np.floor((points[:, :2] - MAP_CONFIG.origin_xy) / MAP_RESOLUTION).astype(int)
        points = points[task.mask[cells[:, 1], cells[:, 0]] > 0.5]
        write_pcd(pcd_path, points)
        return pcd_path, map_path, float(task.observed_mask.mean())
    task_dir = RUNTIME / task.environment
    task_dir.mkdir(parents=True, exist_ok=True)
    if mask_mode == "full":
        stem = "bilinear05_full_observation"
        point_mask = None
    elif mask_mode == "partial":
        probability = format(float(p_mask), ".12g").replace(".", "p")
        if shared_cache_key is None:
            stem = (
                f"bilinear05_path_{int(task.path_id)}_partial_seed_{int(mask_seed)}_"
                f"p_{probability}"
            )
        else:
            safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(shared_cache_key))
            stem = f"bilinear05_shared_{safe_key}_partial_p_{probability}"
        point_mask = np.asarray(task.mask, dtype=np.float32)
    else:
        raise ValueError(
            "Uneven Planner supports only full or partial observation"
        )
    pcd_path = task_dir / f"{stem}.pcd"
    map_path = task_dir / f"{stem}.map"
    if not pcd_path.is_file():
        write_pcd(
            pcd_path,
            elevation_to_dense_xyz(
                task.elevation,
                point_mask,
                point_spacing=0.05,
            ),
        )
    # Upstream treats an empty, readable map file as a valid cache. A zero-byte
    # artifact must therefore be absent so the map is actually built from PCD.
    if map_path.is_file() and map_path.stat().st_size == 0:
        map_path.unlink()
    observed = (
        np.isfinite(task.elevation)
        if point_mask is None
        else (np.isfinite(task.elevation) & (point_mask >= 0.5))
    )
    observation_fraction = float(observed.mean())
    return pcd_path, map_path, observation_fraction


def _parse_path(stdout: str) -> np.ndarray | None:
    points = []
    for line in stdout.splitlines():
        fields = line.strip().split()
        if len(fields) == 4 and fields[0] == "PATH":
            try:
                points.append(tuple(float(value) for value in fields[1:]))
            except ValueError:
                continue
    if len(points) < 2:
        return None
    return np.asarray(points, dtype=np.float32)


def _parse_timings(stdout: str) -> Dict[str, float]:
    match = TIMING_PATTERN.search(stdout)
    if match is None:
        return {}
    return {
        "map_setup_time_s": float(match.group("map")),
        "planner_compute_time_s": float(match.group("planner")),
    }


def _diagnostic_tail(stdout: str, *, lines: int = 20) -> str:
    return "\n".join(stdout.splitlines()[-int(lines) :])


def plan_uneven(
    task,
    *,
    mask_mode: str,
    mask_seed: int,
    p_mask: float,
    timeout_s: float = 180.0,
    shared_map_cache_key: str | None = None,
) -> Dict[str, Any]:
    if getattr(task, "observed_mask", None) is not None:
        with tempfile.TemporaryDirectory(prefix="uneven-") as directory:
            return _plan_uneven(task, mask_mode, mask_seed, p_mask, timeout_s,
                                shared_map_cache_key, Path(directory))
    return _plan_uneven(task, mask_mode, mask_seed, p_mask, timeout_s, shared_map_cache_key, None)


def _plan_uneven(task, mask_mode, mask_seed, p_mask, timeout_s, shared_map_cache_key, directory):
    started = time.perf_counter()
    pcd_path, map_path, observation_fraction = _runtime_inputs(
        task,
        mask_mode=mask_mode,
        mask_seed=mask_seed,
        p_mask=p_mask,
        shared_cache_key=shared_map_cache_key,
        directory=directory,
    )
    pcd_s = time.perf_counter() - started
    input_name = f"{mask_mode}_elevation_pcd_uneven_planner_ros_chain"
    start = np.asarray(task.start, dtype=np.float64)
    goal = np.asarray(task.goal, dtype=np.float64)
    command = ["/opt/ros/noetic/bin/roslaunch"]
    ros_master_port = os.environ.get("MPT_ROS_MASTER_PORT")
    if ros_master_port:
        command.extend(["--port", str(int(ros_master_port))])
    command.extend([
        "uneven_baseline_cli",
        "plan_once.launch",
        f"pcd:={pcd_path}",
        f"map_file:={map_path}",
        f"start_x:={start[0]}",
        f"start_y:={start[1]}",
        f"start_yaw:={start[2]}",
        f"goal_x:={goal[0]}",
        f"goal_y:={goal[1]}",
        f"goal_yaw:={goal[2]}",
        "samples:=200",
        ("observed_height_range:=true" if directory is not None else "observed_height_range:=false"),
        (
            "unknown_distance_threshold:=0.036"
            if directory is not None else "unknown_distance_threshold:=0.15"
            if mask_mode == "partial"
            else "unknown_distance_threshold:=-1.0"
        ),
        (
            "write_map_cache:=true"
            if mask_mode == "full" or shared_map_cache_key is not None
            else "write_map_cache:=false"
        ),
    ])
    env = os.environ.copy()
    env.setdefault("ROS_IP", "127.0.0.1")
    env.setdefault("ROS_HOSTNAME", "localhost")
    if ros_master_port:
        env["ROS_MASTER_URI"] = f"http://localhost:{int(ros_master_port)}"
    env.setdefault("ROS_HOME", str(Path(tempfile.gettempdir()) / "mpt_uneven_ros"))
    env.setdefault("LD_LIBRARY_PATH", "/opt/ros/noetic/lib")
    env["PATH"] = "/opt/ros/noetic/bin:/usr/bin:/bin"
    env["PYTHONPATH"] = "/opt/ros/noetic/lib/python3/dist-packages"
    env["CMAKE_PREFIX_PATH"] = f"{WORKSPACE / 'devel'}:/opt/ros/noetic"
    env["ROS_PACKAGE_PATH"] = f"{WORKSPACE / 'src'}:/opt/ros/noetic/share"
    started = time.perf_counter()
    with subprocess.Popen(command, cwd=REPO, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, start_new_session=True) as process:
        timeout = False
        try:
            stdout, _ = process.communicate(timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            timeout = True
            os.killpg(process.pid, signal.SIGINT)
            try:
                stdout, _ = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, _ = process.communicate()
        except KeyboardInterrupt:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
            raise
    wall_s = time.perf_counter() - started

    path = _parse_path(stdout)
    timings = _parse_timings(stdout)
    map_report = re.search(r"MAP_SETUP_S\s+([0-9.eE+-]+)", stdout)
    map_s = timings.get("map_setup_time_s", float(map_report[1]) if map_report else None)
    timings["setup_time_ms"] = (pcd_s + map_s) * 1000 if map_s is not None else None
    compute_s = timings.get("planner_compute_time_s")
    timings["query_time_ms"] = compute_s * 1000 if compute_s is not None else None
    timings["process_wall_ms"] = wall_s * 1000
    if timeout or process.returncode != 0 or path is None or not np.isfinite(path).all():
        if timeout:
            failure_reason = "timeout"
        elif "FAILURE no_frontend_path" in stdout:
            failure_reason = "no_frontend_path"
        elif "FAILURE invalid_frontend_path" in stdout:
            failure_reason = "invalid_frontend_path"
        elif "FAILURE optimizer_status=" in stdout:
            failure_reason = "optimizer_failure"
        elif "process has died" in stdout:
            failure_reason = "ros_node_died"
        elif process.returncode != 0:
            failure_reason = f"ros_exit_{process.returncode}"
        else:
            failure_reason = "no_path_output"
        result = {
            "found": False,
            "path": None,
            "expansions": None,
            "failure_reason": failure_reason,
            "input": input_name,
            "observation_fraction": observation_fraction,
            "diagnostic_tail": _diagnostic_tail(stdout),
        }
        result.update(timings)
        return result
    result = {
        "found": True,
        "path": path,
        "expansions": int(path.shape[0]),
        "failure_reason": None,
        "input": input_name,
        "observation_fraction": observation_fraction,
    }
    result.update(timings)
    for name, prefix in (("curvature", "CURVATURE"), ("curvature_audit", "CURVATURE_AUDIT"),
                         ("endpoint_tangent_yaw", "ENDPOINT_TANGENT")):
        values = re.findall(rf"^{prefix} (.+)$", stdout, flags=re.MULTILINE)
        if values:
            result[name] = np.fromstring(" ".join(values), sep=" ")
    return result
