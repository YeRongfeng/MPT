"""Prepare, execute and report the paired three-scene ODE diagnostic.

Run with the project inference Python; ROS nodes use system Python separately.
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .controller_profiles import CONFIG, TEB_REFERENCE, ROOT, load_config


YRF = Path("/home/sdu/yrf")
ASSETS = YRF / "src/sim_environment_arranger"
ROS_SETUP = ROOT / "simulation/ros_ws/devel/setup.bash"
GRID_PATH = ROOT / "simulation/ros_ws/runtime/map_my_full_grid.npz"


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def runtime_environment(config, runtime):
    env = dict(os.environ)
    for var, directory in {"TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp", "MPLCONFIGDIR": "mpl",
                           "XDG_CACHE_HOME": "cache", "ROS_HOME": "ros_home",
                           "ROS_LOG_DIR": "ros_logs", "GAZEBO_LOG_PATH": "gazebo_logs"}.items():
        target = runtime / directory
        target.mkdir(exist_ok=True, parents=True)
        env[var] = str(target)
    env.update(ROS_MASTER_URI=f"http://127.0.0.1:{config['ros_port']}",
               GAZEBO_MASTER_URI=f"http://127.0.0.1:{config['gazebo_port']}",
               GAZEBO_MODEL_DATABASE_URI="", ROS_IP="127.0.0.1", ROS_HOSTNAME="localhost",
               PYTHONDONTWRITEBYTECODE="1", GAZEBO_MODEL_PATH=str(ASSETS / "model"),
               PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python")
    return env


def prepare(config, run, device):
    import numpy as np
    import torch

    from path_meanflow.inference.planner import PathMeanFlowPlanner
    from simulation.gazebo_benchmark.vehicle_physics import path_margin, scout_geometry
    from .obstacle_spawner import footprint, gentle_corridor, place_obstacles
    from .planning import astar_reference, reference_audit, straight_reference
    from .scene_builder import audit_registration, build_scene, crop_grid, load_grid, read_pcd

    pcd = read_pcd(ASSETS / "pcd/map_my.pcd")
    full = load_grid(GRID_PATH)
    grid = crop_grid(full)
    audit = audit_registration(pcd, full, ASSETS / "world/map_my/map_my.world",
                               ASSETS / "model/map_my/meshes/map_my.dae")
    write_json(run / "registration.json", audit)
    torch.set_num_threads(2)
    planner = PathMeanFlowPlanner(ROOT / config["checkpoint"], device)
    body = scout_geometry(TEB_REFERENCE / "frozen_robot.urdf")
    manifest = []
    for spec in config["tasks"]:
        started = time.perf_counter()
        tid = spec["id"]
        start, goal = np.asarray(spec["start"]), np.asarray(spec["goal"])
        obstacles = place_obstacles(grid, spec["obstacles"], start, goal)
        scene = build_scene(grid, pcd, obstacles, start, goal, survey_seed=spec["survey_seed"],
                            route_mode=spec["route_mode"], scan_fraction=spec["scan_fraction"])
        if scene.observed.all():
            raise RuntimeError(f"Task {tid} fell back to full coverage")
        for solid in obstacles:
            support = footprint(solid, grid, conservative=True)
            if not (scene.synthetic_hits[solid.name] and scene.obstacle_mask[support].all()):
                raise RuntimeError(f"Task {tid}: solid {solid.name} does not agree with the observed obstacle grid")
        if not gentle_corridor(grid, ~scene.obstacle_mask, start, goal):
            raise RuntimeError(f"Task {tid}: no gentle 0.40 m corridor after segmentation")
        task = scene.planning_task(tid, start, goal)
        costmap = scene.controller_occupancy(obstacles, config["costmap_resolution_m"])
        scene_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        good, _, gate = planner.plan(task.normals, task.mask, start, goal,
                                     seed=config["source_seed"] + tid,
                                     num_candidates=config["num_candidates"],
                                     curvature_limit=config["curvature_limit"], return_diagnostics=True)
        good_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        cap = astar_reference(scene, start, goal, config["cap_local"]["reference_clearance_m"])
        cap_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        bad = straight_reference(start, goal)
        bad_ms = (time.perf_counter() - started) * 1000
        audits = {key: reference_audit(path, grid, obstacles) for key, path in
                  (("good_path", good), ("bad_path", bad), ("cap_path", cap))}
        audits["bad_path"]["scout_quasi_static"] = path_margin(bad, grid.normals, body)
        if not gate["gate_passed"] or not audits["good_path"]["in_bounds"]:
            raise RuntimeError(f"Task {tid}: the fixed Gate@16 plan failed: {gate}")
        if obstacles and (not audits["bad_path"]["centerline_solid_penetrations_m"]
                          or audits["good_path"]["minimum_centerline_clearance_m"] < .40):
            raise RuntimeError(f"Task {tid}: reference solid-clearance qualification failed")
        # Save the exact arrays used by the ROS worker and plotting code.
        np.savez_compressed(run / f"task_{tid}.npz", x=grid.x, y=grid.y, elevation=grid.elevation,
                            normals=grid.normals, observed=scene.observed,
                            visible_elevation=task.elevation, visible_normals=task.normals,
                            planning_mask=task.mask, obstacle_mask=scene.obstacle_mask,
                            obstacle_height=scene.obstacle_height, raw_segmentation=scene.raw_segmentation,
                            costmap_occupancy=costmap, costmap_resolution=config["costmap_resolution_m"],
                            uav_route=scene.uav_route, points=scene.points,
                            good_path=good, bad_path=bad, cap_path=cap)
        manifest.append({**spec, "obstacles": [asdict(solid) for solid in obstacles],
                         "segmentation": scene.metadata, "observed_solid_returns": scene.synthetic_hits,
                         "gate": gate, "reference_audits": audits, "scene_setup_ms": scene_ms,
                         "plan_time_ms": {"good_path": good_ms, "bad_path": bad_ms, "cap_path": cap_ms}})
        print(f"Task {tid} ready: Gate {gate['gate_passed_count']}/16, "
              f"UAV coverage {scene.observed.mean():.1%}, {len(obstacles)} solids", flush=True)
    write_json(run / "manifest.json", {"tasks": manifest, "config": config, "inference_device": device})


def run_ros(config, run, runtime, names):
    env = runtime_environment(config, runtime)
    # Keep Conda libraries and Python out of the ROS1/Gazebo process.
    for name in ("LD_LIBRARY_PATH", "PYTHONPATH", "ROS_PACKAGE_PATH", "CMAKE_PREFIX_PATH", "LD_PRELOAD"):
        env.pop(name, None)
    env["PATH"] = "/usr/bin:/bin:/opt/ros/noetic/bin"
    cmd = [
        "/bin/bash", "-c",
        'source "$1/devel/setup.bash" && source "$2" && '
        'export PYTHONPATH="$3:${PYTHONPATH}" ROS_PACKAGE_PATH="$4:${ROS_PACKAGE_PATH}" && '
        'shift 4 && exec /usr/bin/python3 -m simulation.gazebo_benchmark.ros_execution "$@"',
        "gazebo_benchmark", str(YRF), str(ROS_SETUP), str(ROOT), str(TEB_REFERENCE / "ros_packages"),
        str(run), *names,
    ]
    with (run / "ros_execution.log").open("w") as log:
        with subprocess.Popen(cmd, env=env, cwd=run, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True) as worker:
            def stop(_sig, _frame):
                raise KeyboardInterrupt

            previous = signal.signal(signal.SIGTERM, stop)
            try:
                return worker.wait()
            except KeyboardInterrupt:
                worker.terminate()
                return worker.wait()
            finally:
                signal.signal(signal.SIGTERM, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-id", default=time.strftime("smoke_%Y%m%d_%H%M%S"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    parser.add_argument("--profiles", nargs="+",
                        choices=("loose", "standard", "strict", "cap_local"))
    args = parser.parse_args()
    config = load_config(args.config)
    runtime = ROOT / config["runtime"]
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("Run ID must be a single directory name")
    run = runtime / args.run_id
    run.mkdir(exist_ok=True, parents=True)
    os.environ.update(runtime_environment(config, runtime))
    if not args.report_only:
        if (run / "execution.json").exists():
            parser.error("Use a new run ID for another physical batch")
        prepare(config, run, args.device)
        if args.prepare_only:
            return 0
        names = args.profiles or [*config["strict_teb"]["profiles"], "cap_local"]
        status = run_ros(config, run, runtime, names)
    else:
        status = 0
    from .report import write_report

    write_report(run, ROOT / config["diagnostics"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
