"""Evaluate the frozen CA20 queues with the Studio observation and shared audits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.update(TMPDIR="/home/sdu/tmp", MPLCONFIGDIR="/home/sdu/tmp/matplotlib",
                  LD_LIBRARY_PATH="/home/sdu/miniconda3/envs/vim/lib",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import torch
import yaml

from apps.data_tools.audit_ca20_test_dataset import frozen_queues
from apps.studio.engine import GRID_INFO, Scene, eroded, inside_box, observation_for, read_pickle
from baselines.common import PlanningTask, load_environment
from baselines.evaluate import score_plan
from baselines.neural_astar import plan_neural_astar_spline
from baselines.neural_baselines import plan_neural_baseline
from baselines.t_hybrid import plan_t_hybrid_smooth
from baselines.uneven import plan_uneven
from path_meanflow.config import CANONICAL_MAP_CONFIG as GRID, MAP_CONFIG as WORLD, SAFETY_COST_CONFIG as SAFETY
from path_meanflow.geometry.canonical import canonicalize_pose, canonicalize_trajectory, decanonicalize_trajectory
from path_meanflow.geometry.poses import normalize_poses
from path_meanflow.geometry.raster import crossed_cells_ok
from path_meanflow.inference.planner import CANONICALIZATION_SEMANTICS, load_inference_model
from path_meanflow.inference.visible_gate import _select, sample_batch_candidates, score_visible_candidates
from path_meanflow.perception.raster_inputs import MASK_NOISE_SEED_OFFSET, MASK_NOISE_STD
from path_meanflow.perception.raster_inputs import build_masked_normal_input, forest_checkpoint_normals
from path_meanflow.physics.sampling import _sample_mask

HERE = Path(__file__).resolve().parent
WORK = Path("runs") / HERE.name
DATA = Path("data/datasets/forest_20m_pcseg_test")
PROTOCOL = DATA / "FROZEN_TEST_PROTOCOL.json"
UNEVEN_CONFIG = Path("baselines/uneven_ros/config/run_all.yaml")
OURS, DDIM, CFM, DET, ASTAR, UNEVEN, THYBRID = (
    "hybrid_u15k", "spline_ddim_guidance", "cfm_ode_nfe20", "det_spline_reg",
    "neural_astar_spline", "uneven_planner", "t_hybrid_astar_smooth",
)
STAGE2 = {
    "baseline_u10k": "data/releases/forest_stage2_main.pth",
    "baseline_u12k5": "data/releases/forest_stage2_balanced.pth",
    "baseline_u15k": "data/releases/forest_stage2_strict_curv.pth",
    "cf_only_u12k5": "runs/stage2_abl_cf_only/u12500.pth",
    "curv_only_u12k5": "runs/stage2_abl_curv_only/u12500.pth",
    "full_u15k": "runs/stage2_cf_curv_full_r2/u15000.pth",
    OURS: "runs/stage2_hybrid_cf_curv/u15000.pth",
}
NEURAL = {
    DDIM: ("baselines/checkpoints/spline_ddim_forest_pcseg.pth", 16, 0.3),
    CFM: ("baselines/checkpoints/cfm_ode_forest_pcseg.pth", 16, None),
    DET: ("baselines/checkpoints/det_spline_reg_s2_u10000.pth", 1, None),
}
ASTAR_CHECKPOINT = "baselines/checkpoints/neural_astar_forest_pcseg.pth"
BUDGETS = (1, 2, 4, 8, 16)
STRICT = "strict_1p6_ok"
NATIVE = (UNEVEN, THYBRID)


def constrain_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


@lru_cache(maxsize=1)
def queues():
    protocol = json.loads(PROTOCOL.read_text())
    if protocol["queues"] != frozen_queues():
        raise ValueError("Unexpected frozen CA20 queues")
    return protocol["queues"]


def keys(queue):
    return [tuple(key) for key in queues()[queue]["tasks"]]


def paired_keys():
    return [key for key in keys("Test-B") if key[1] == 0]


@lru_cache(maxsize=1)
def load_scene(environment):
    directory = DATA / "test" / environment
    terrain = load_environment(directory)
    elevation = terrain["elevation"]
    normals = forest_checkpoint_normals(terrain["normals"])
    valid = np.asarray(terrain["valid_mask"], dtype=bool)
    obstacles = np.asarray(terrain["obstacle_mask"], dtype=bool)
    stability = terrain["cost_map"]
    if stability is None or stability.shape != (*WORLD.map_shape, 36):
        raise ValueError(f"{environment} lacks its 3D yaw-v5 cache")
    slope = np.degrees(np.arctan2(np.linalg.norm(normals[..., :2], axis=-1), np.abs(normals[..., 2])))
    scene = Scene(elevation, normals, slope, valid, obstacles, eroded(valid & ~obstacles), stability, [])
    return scene, read_pickle(directory / "map.p")["task_endpoints"]


def task_for(key, queue):
    queue_settings = queues()[queue]
    env, path_id = key
    scene, poses = load_scene(env)
    start, goal = torch.as_tensor(np.asarray(poses[path_id]), dtype=torch.float32)
    obs = observation_for(scene, start, goal, dict(mode=queue_settings["observation"],
                                                  mask_seed=queue_settings["mask_seed"]))
    visible = obs.world_observed & scene.valid
    obstacles = visible & (scene.pcseg | obs.auto_extra_world)
    free = visible & ~obstacles
    mask = obs.effective_world & eroded(free)
    elevation = np.where(visible, scene.elevation, np.nan)
    normals = np.where(visible[..., None], forest_checkpoint_normals(scene.world_normals), 0)
    task = PlanningTask(env, path_id, start.numpy(), goal.numpy(), None, elevation, normals, mask,
                        ~mask, scene.stability, obs.metadata, observed_mask=obs.world_observed,
                        visible_obstacle_mask=obstacles, visible_free_mask=free,
                        visible_normals=normals, visible_elevation=elevation,
                        physical_center_mask=scene.world_free)
    return task, scene, obs


def prepare_condition(model, metadata, device, task, obs, mask_seed):
    if metadata.get("canonicalization_semantics") != CANONICALIZATION_SEMANTICS:
        raise ValueError("Expected a canonical-frame checkpoint")
    start, goal = map(torch.from_numpy, (task.start, task.goal))
    poses = [canonicalize_pose(pose, start, goal) for pose in (start, goal)]
    endpoint_xy = torch.stack(poses)[None, :, :2]
    if not (inside_box(*start[:2]) and inside_box(*goal[:2])
            and (_sample_mask(endpoint_xy, obs.canonical_mask, GRID_INFO, mode="nearest") > .5).all()):
        raise ValueError("start/goal lies in unknown or forbidden vehicle-center space")
    values = build_masked_normal_input(
        obs.values[1:4].transpose(1, 2, 0), obs.canonical_mask, mask_seed + MASK_NOISE_SEED_OFFSET,
        noise_std=float(metadata.get("mask_noise_std", MASK_NOISE_STD)),
    )
    image = torch.from_numpy(values.transpose(2, 0, 1)).contiguous()[None].to(device)
    a, b = normalize_poses(*poses, model.coordinate_scale, device)
    return image, a, b, start.to(device), goal.to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def audit_plan(method, task, obs, plan, elapsed, keep_path):
    row = score_plan(method, task, plan, elapsed, "dynamic_partial")
    if row["found"]:
        path = plan["path"]
        start, goal = map(torch.from_numpy, (task.start, task.goal))
        local = canonicalize_trajectory(torch.from_numpy(path[:, :2]), start, goal).numpy()
        # All planners are judged against the original Studio raster. The world
        # projection is a planner input for methods that require world grids.
        row["forb_ok"] = bool(row["box_ok"] and crossed_cells_ok(local, obs.canonical_mask, GRID))
        row["hits_added_obstacle"] = not crossed_cells_ok(local, obs.canonical_auto_free, GRID)
        row["clear_ok"] = (row["clear_ok"] and not row["hits_added_obstacle"]
                           and crossed_cells_ok(path[:, :2], task.physical_center_mask, WORLD))
        valid = all(row[field] for field in ("finite_ok", "clear_ok", "forb_ok", "stab_ok", "yaw_ok"))
        row[STRICT] = row["strict_valid"] = bool(valid and row["curv_1p6_ok"])
        row["strict_2p1_ok"] = bool(valid and row["curv_2p1_ok"])
        if row["curvature_source"] != "analytic_1001" and row.get("postprocess_status") != "safe_raw_fallback":
            raise ValueError(f"Missing analytic audit for {method}")
        if "curvature_audit" in plan and len(plan["curvature_audit"]) != 1001:
            raise ValueError(f"Wrong analytic audit grid for {method}")
        if keep_path:
            row["xy"] = path[:, :2].tolist()
    if row.get("failure_reason") in {"ros_node_died", "no_path_output"} or str(
        row.get("failure_reason")
    ).startswith(("ros_exit_", "t_hybrid_exit_")):
        raise RuntimeError(f"{method} {task.environment}: {row}")
    row["mask_mode"] = obs.metadata["mode"]
    return row


def path_plan(path, curvature, audit):
    return dict(path=path, found=True, curvature=curvature, curvature_audit=audit,
                endpoint_tangent_yaw=path[[0, -1], 2], expansions=None,
                input="canonical_visible_normals", failure_reason=None)


@torch.inference_mode()
def pmf_predictions(model, metadata, device, task, obs, settings, budgets):
    started = perf_counter()
    try:
        image, a, b, start, goal = prepare_condition(model, metadata, device, task, obs,
                                                     settings["mask_seed"])
    except ValueError as exc:
        if "lies in unknown or forbidden vehicle-center space" not in str(exc):
            raise
        rejected = dict(path=None, found=False, expansions=0, input="canonical_visible_normals",
                        failure_reason="occupied_endpoint", setup_time_ms=(perf_counter()-started)*1000,
                        query_time_ms=0.0)
        return {k: rejected for k in budgets}, [], []
    sync(device)
    setup_ms = (perf_counter() - started) * 1000
    query_times = {}
    for k in budgets:
        started = perf_counter()
        rng = torch.Generator(device="cpu").manual_seed(settings["source_seed"])
        # Match Studio's CPU draw block and time each budget's actual forward pass.
        noise = torch.randn(16, model.num_edges, 2, generator=rng)[:k].to(device)
        geometry, audit = sample_batch_candidates(model, image, a, b, noise)
        if k > 1:
            scores = score_visible_candidates(image, geometry, audit)
            index, passed = _select(scores)
            index, passed = int(index), bool(passed)
            int(scores["gate_all_ok"].sum())
        else:
            index = 0
        selected = decanonicalize_trajectory(
            torch.cat((geometry["position"][index], geometry["yaw"][index, :, None]), dim=-1), start, goal,
        )
        selected.cpu()
        geometry["curvature"][index].cpu()
        audit[index].cpu()
        sync(device)
        query_times[k] = (perf_counter() - started) * 1000

    # Evaluate every budget from the exact same sixteen decoded proposals.
    # Its standalone timing above excludes this offline audit and transfer.
    paths = decanonicalize_trajectory(
        torch.cat((geometry["position"], geometry["yaw"][..., None]), dim=-1), start, goal,
    ).cpu().numpy()
    proposals = list(zip(paths, geometry["curvature"].cpu().numpy(), audit.cpu().numpy()))
    finite = [bool(np.isfinite(path).all() and np.isfinite(curvature).all() and np.isfinite(dense).all())
              for path, curvature, dense in proposals]
    scores["gate_all_ok"] = scores["gate_all_ok"] & torch.as_tensor(finite, device=device)
    predictions = {}
    for k in budgets:
        if k == 1:
            index, passed, pass_count = 0, finite[0], None
            reason = None if passed else "nonfinite_path"
        else:
            prefix = {name: value[:k] for name, value in scores.items()}
            index, passed = _select(prefix)
            index, passed = int(index), bool(passed)
            pass_count = int(prefix["gate_all_ok"].sum())
            reason = None if passed else "visible_gate_rejected"
        chosen = path_plan(*proposals[index])
        chosen.update(found=passed, path=chosen["path"] if passed else None, expansions=k,
                      failure_reason=reason, gate_passed_count=pass_count,
                      setup_time_ms=setup_ms, query_time_ms=query_times[k])
        predictions[k] = chosen
    return predictions, proposals, finite


def pmf_rows(method, model, metadata, device, task, obs, settings, budgets, *, oracle, keep_path):
    predictions, proposals, finite = pmf_predictions(model, metadata, device, task, obs, settings, budgets)
    flags = []
    if oracle:
        flags = [
            valid and float(np.max(np.abs(proposal[2]))) <= 1.6 + SAFETY.hard_constraint_epsilon
            and audit_plan(method, task, obs, path_plan(*proposal), 0, False)[STRICT]
            for valid, proposal in zip(finite, proposals, strict=True)
        ]
    rows = {}
    for k, chosen in predictions.items():
        row = audit_plan(method, task, obs, chosen, 0, keep_path and k == 16)
        if oracle:
            row["oracle_safe"] = any(flags[:k])
            row["oracle_passed_count"] = sum(flags[:k])
        rows[str(k)] = row
    return rows


def baseline_row(method, device, task, obs, settings, keep_path):
    view = task.planner_view()
    started = perf_counter()
    if method == UNEVEN:
        plan = plan_uneven(view, mask_mode=settings["observation"], mask_seed=settings["mask_seed"],
                           p_mask=settings["p_mask"], timeout_s=180.0)
    elif method == THYBRID:
        plan = plan_t_hybrid_smooth(view)
    elif method == ASTAR:
        plan = plan_neural_astar_spline(view, checkpoint=ASTAR_CHECKPOINT, device=device)
    else:
        checkpoint, count, eta = NEURAL[method]
        prepare = partial(prepare_condition, task=view, obs=obs, mask_seed=settings["mask_seed"])
        plan = plan_neural_baseline(view, method=method, source_seed=settings["source_seed"], device=device,
                                    checkpoint=checkpoint, count=count, eta=eta, prepare_inputs=prepare)
    elapsed = perf_counter() - started
    return audit_plan(method, task, obs, plan, elapsed, keep_path)


def evaluate(method, queue, device, tasks, dest):
    model = metadata = None
    device = torch.device(device)
    settings = {key: value for key, value in queues()[queue].items() if key != "tasks"}
    checkpoint = STAGE2.get(method, ASTAR_CHECKPOINT if method == ASTAR else NEURAL.get(method, (None,))[0])
    spec = dict(method=method, queue=queue, device=str(device), checkpoint=checkpoint,
                settings=settings, tasks=tasks)
    header = json.dumps(spec)
    if dest.exists():
        with dest.open() as existing:
            if existing.readline().rstrip("\n") != header:
                raise ValueError(f"Mismatched cached evaluation in {dest}")
            completed = [json.loads(line) for line in existing]
        if [(row["environment"], row["path_id"]) for row in completed] != tasks[:len(completed)]:
            raise ValueError(f"Wrong task order in {dest}")
        if len(completed) == len(tasks):
            return dest
    else:
        dest.write_text(header + "\n")
        completed = []

    if method in STAGE2:
        model, metadata = load_inference_model(checkpoint, device)
    budgets = BUDGETS if method == OURS and queue == "Test-B" else (1, 16)

    def query(key):
        task, _, obs = task_for(key, queue)
        keep_path = key[1] == 0 and queue == "Test-B" and (
            device.type == "cuda" or (method in (*NATIVE, ASTAR) and len(tasks) != 20))
        if model is None:
            values = baseline_row(method, device, task, obs, settings, keep_path)
        else:
            values = pmf_rows(method, model, metadata, device, task, obs, settings, budgets,
                              oracle=device.type == "cuda", keep_path=keep_path)
        return dict(environment=key[0], path_id=key[1], values=values)

    if method not in NATIVE and not completed:
        for key in tasks[:3]:
            query(key)
    with dest.open("a", buffering=1) as log:
        for index, key in enumerate(tasks[len(completed):], start=len(completed) + 1):
            log.write(json.dumps(query(key), allow_nan=False) + "\n")
            if index % (5 if method in NATIVE else 50) == 0 or index == len(tasks):
                print(f"{queue} {method} {device} {dest.stem}: {index}/{len(tasks)}", flush=True)
    return dest


def shard(method, index):
    constrain_threads()
    tasks = keys("Test-B") if method == ASTAR else paired_keys()
    with TemporaryDirectory(prefix=f"ca20-{method}-{index}-") as ros:
        os.environ.update(ROS_HOME=ros, ROS_LOG_DIR=str(Path(ros) / "log"),
                          MPT_ROS_MASTER_PORT=str(12420 + index))
        return evaluate(method, "Test-B", "cpu", tasks[index::4], WORK / f"{method}-{index}.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("cuda", "cpu", *NATIVE, ASTAR))
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.arm in (*NATIVE, ASTAR):
        if args.arm == UNEVEN:
            config = yaml.safe_load(UNEVEN_CONFIG.read_text())
            if (config["alm_traj_opt"]["max_kap"], config["kino_astar"]["max_steer"]) != (1.6, 0.394179):
                raise ValueError("Uneven Planner is not set to the frozen 1.6 m⁻¹ configuration")
        with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
            for future in [pool.submit(shard, args.arm, index) for index in range(4)]:
                future.result()
        return
    constrain_threads()
    if args.arm == "cpu":
        tasks = paired_keys()[:20]
        for method in (OURS, *NEURAL, ASTAR):
            evaluate(method, "Test-B", "cpu", tasks, WORK / f"cpu-{method}.jsonl")
    else:
        tasks = keys("Test-B")
        for method in (*STAGE2, *NEURAL):
            evaluate(method, "Test-B", "cuda", tasks, WORK / f"cuda-{method}.jsonl")
        evaluate(OURS, "Test-C", "cuda", keys("Test-C"), WORK / "cuda-test-c.jsonl")


if __name__ == "__main__":
    main()
