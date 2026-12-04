"""Shared development requests, paired evaluations, and scoring tables."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
import json

import numpy as np
import torch

from baselines.validate_neural_baselines import MODES, PASS_FIELDS, TASKS
from baselines.common import development_endpoints, load_environment, make_task, wrap_angle
from baselines.evaluate import score_plan
from baselines.path_meanflow import load_path_meanflow, plan_path_meanflow
from path_meanflow.config import DEFAULT_SEED, MAP_CONFIG, discover_environments
from path_meanflow.geometry.canonical import decanonicalize_trajectory
from path_meanflow.geometry.raster import polyline_cells
from path_meanflow.inference.planner import _prepare_inputs
from path_meanflow.inference.visible_gate import _select, sample_batch_candidates, score_visible_candidates
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle
from path_meanflow.training.dataset import read_pickle


DATA = Path("data/datasets/forest_dev")
SEED = DEFAULT_SEED
METHODS = {1: "path_meanflow_stage2", 16: "path_meanflow_gate16"}
MODE_LABELS = {1: "K=1", 16: "Gate@16"}
STRICT = "strict_1p6_ok"


def read(path):
    return json.loads(path.read_text())


def key(row):
    return row["environment"], row["path_id"]


@lru_cache(maxsize=1)
def validation_endpoints():
    """Keep the classic-baseline endpoint convention and include the 100 path_0 requests."""
    poses = dict(development_endpoints(DATA, "val"))
    for environment in discover_environments(DATA / "val"):
        for path_id, endpoints in read_pickle(DATA / "val" / environment / "map.p")["task_endpoints"].items():
            task_key = environment, int(path_id)
            if task_key not in poses:
                value = np.asarray(endpoints, dtype=np.float32).copy()
                value[:, 2] = wrap_angle(value[:, 2])
                poses[task_key] = value
    return poses


def task_for(key, mode):
    environment, path_id = key
    return make_task(DATA / "val" / environment, path_id, mask_mode=mode, mask_seed=SEED,
                     endpoint_poses=validation_endpoints()[key])


def query(task, name, count, checkpoints):
    return plan_path_meanflow(task.planner_view(), checkpoint=str(checkpoints[name]),
                              source_seed=SEED, device="cuda", num_candidates=count)


def evaluate(tasks, names, tag, *, run, checkpoints):
    results = {}
    for mode in MODES:
        file = run / f"{tag}_{mode}.json"
        if file.exists():
            saved = read(file)
            arms = [(name, count) for name in names for count in METHODS]
            if (saved["mask_seed"], saved["split"], saved["mode"]) != (SEED, "val", mode):
                raise ValueError(f"Wrong protocol in {file}")
            if [(arm["name"], arm["count"]) for arm in saved["arms"]] != arms:
                raise ValueError(f"Wrong checkpoint arms in {file}")
            for arm in saved["arms"]:
                checkpoint = str(checkpoints[arm["name"]])
                if arm["checkpoint"] != checkpoint:
                    raise ValueError(f"Wrong checkpoint path in {file}")
                if [key(row) for row in arm["records"]] != tasks:
                    raise ValueError(f"Wrong task keys in {file}")
                results[mode, arm["name"], arm["count"]] = arm["records"]
            continue
        records = {(name, count): [] for name in names for count in METHODS}
        for task_index, task_key in enumerate(tasks):
            task = task_for(task_key, mode)
            if task_index == 0:
                for name, count in records:
                    query(task, name, count, checkpoints)
            order = tuple(records) if task_index % 2 == 0 else tuple(reversed(records))
            for name, count in order:
                planned = query(task, name, count, checkpoints)
                records[name, count].append(score_plan(METHODS[count], task, planned, 0., mode))
            if (task_index + 1) % 100 == 0 or task_index + 1 == len(tasks):
                print(f"{tag} {mode} {task_index + 1}/{len(tasks)}", flush=True)
        arms = [dict(name=name, count=count, checkpoint=str(checkpoints[name]), records=rows)
                for (name, count), rows in records.items()]
        payload = dict(split="val", mask_seed=SEED, mode=mode, arms=arms)
        temporary = file.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
        temporary.replace(file)
        results.update({(mode, name, count): rows for (name, count), rows in records.items()})
    return results


def reference(mode, path, screen):
    payload = read(path)
    by_task = {key(row): row for row in payload["records"]}
    if (not payload["complete"] or payload["split"] != "val" or payload["mask_seed"] != SEED
            or payload["mask_mode"] != mode or set(by_task) != {key(row) for row in screen}):
        raise ValueError(f"Unpaired baseline {path}")
    for row in screen:
        if any(row[field] != by_task[key(row)][field] for field in ("start", "goal", "observation")):
            raise ValueError(f"Changed observation in {path} for {key(row)}")
    return list(by_task.values())


def table_row(name, rows):
    passes = [sum(row[field] for row in rows) for field in ("found", *PASS_FIELDS)]
    found = passes[0]
    precision = " / ".join(f"{n / found:.1%}" for n in passes[-2:]) if found else "—"

    def average(field):
        values = [row[field] for row in rows if row.get(field) is not None]
        return f"{mean(values):.2f}" if values else "—"

    fields = [name, *(f"{count}/{len(rows)}" for count in passes), precision,
              average("path_length_m"), average("peak_curvature"), average("query_time_ms")]
    return "| " + " | ".join(fields) + " |"


TABLE_HEADER = (
    "| 模型 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | 放行精度 1.6 / 2.1 | Len m | Peak κ m⁻¹ | Query ms |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


@torch.inference_mode()
def rejected_probe(task, name):
    """Inspect the rejected proposal the gate ranks first, outside latency timing."""
    model, checkpoint, device = load_path_meanflow(str(CHECKPOINTS[name]), "cuda")
    seed = SEED + task.path_id * 1_000_003
    image, start, goal, world_start, world_goal = _prepare_inputs(
        model, checkpoint, device, task.visible_normals, task.mask, task.start, task.goal, seed, visible_only=True,
    )
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(16, model.num_edges, 2, generator=rng).to(device)
    geometry, audit = sample_batch_candidates(model, image, start, goal, noise)
    scores = score_visible_candidates(image, geometry, audit)
    index, passed = _select(scores)
    if passed.item():
        raise RuntimeError("Visible Gate replay changed the release decision")
    index = int(index.item())
    flags = [label for field, label in (("mask_ok", "可见掩码"), ("vis_stab_ok", "可见稳定性"), ("curv_ok", "曲率"))
             if not scores[field][index].item()]
    pose = torch.cat((geometry["position"][index], geometry["yaw"][index, :, None]), dim=1)
    path = decanonicalize_trajectory(pose, world_start, world_goal).cpu().numpy()
    return dict(found=True, path=path, expansions=16, input="diagnostic",
                curvature=geometry["curvature"][index].cpu().numpy(), curvature_audit=audit[index].cpu().numpy(),
                endpoint_tangent_yaw=path[[0, -1], 2]), flags


def failure_reason(tasks, mode, name, count, rows):
    for ordinal, (task_key, row) in enumerate(zip(tasks, rows, strict=True), 1):
        if row[STRICT]:
            continue
        task = task_for(task_key, mode)
        planned = query(task, name, count)
        flags = []
        if planned.get("failure_reason") == "visible_gate_rejected":
            planned, gates = rejected_probe(task, name)
            flags.append(f"Gate 拒绝（{'、'.join(gates)}）")
        if planned["path"] is None:
            flags.append({"occupied_endpoint": "端点不可用", "nonfinite_path": "轨迹数值非有限"}.get(
                planned["failure_reason"], str(planned["failure_reason"])))
            yield ordinal, task_key, flags, None
            continue
        audit = score_plan(METHODS[count], task, planned, 0., mode)
        env = load_environment(DATA / "val" / task.environment)
        static = np.asarray(env["obstacle_mask"]) > .5
        dynamic = task.visible_obstacle_mask & ~static
        cells, inside = polyline_cells(planned["path"][:, :2], static.shape, MAP_CONFIG.bounds, MAP_CONFIG.resolution)
        for obstacle, label in ((static, "撞静态障碍"), (dynamic, "撞动态障碍")):
            if obstacle.any() and not erode_mask_for_vehicle(~obstacle)[cells].all():
                flags.append(label)
        if not inside or not audit["box_ok"]:
            flags.append("地图边界")
        if not audit["clear_ok"] and not any(flag in flags for flag in ("撞静态障碍", "撞动态障碍", "地图边界")):
            flags.append("物理净空")
        if not audit["forb_ok"]:
            flags.append("禁区或未知区")
        if not audit["stab_ok"]:
            flags.append("稳定性")
        if not audit["curv_1p6_ok"]:
            flags.append("曲率超限")
        if not audit["yaw_ok"]:
            flags.append("端点位姿")
        yield ordinal, task_key, flags, audit["peak_curvature"]


def paired_delta(old, new, excluded=(), *, field=STRICT):
    groups = defaultdict(list)
    for before, after in zip(old, new, strict=True):
        if key(before) != key(after):
            raise ValueError("Unpaired records")
        if key(before) not in excluded:
            groups[before["environment"]].append(int(after[field]) - int(before[field]))
    changes = Counter(delta for cluster in groups.values() for delta in cluster)
    totals = np.array([sum(cluster) for cluster in groups.values()])
    sizes = np.array([len(cluster) for cluster in groups.values()])
    draw = np.random.default_rng(SEED).integers(len(groups), size=(10_000, len(groups)))
    low, high = np.quantile(totals[draw].sum(1) / sizes[draw].sum(1), [.025, .975]) * 100
    return changes[1], changes[-1], 100 * totals.sum() / sizes.sum(), low, high
