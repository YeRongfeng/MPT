"""Create, plan, and summarize paired preliminary Gazebo tasks.

The outputs from this module are diagnostics. They are deliberately kept
separate from the validation and final-evidence pipelines.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from path_meanflow.config import DEFAULT_SOURCE_SEED
from path_meanflow.config import MAP_CONFIG, MAP_RESOLUTION, SAFETY_COST_CONFIG
from simulation.live_planning import (
    DEFAULT_STAGE2_CHECKPOINT,
    _serializable_result,
    build_live_task,
    load_live_crop,
    plan_live_task,
)


EVIDENCE_LABEL = "simulation_preliminary_diagnostic_not_formal_evidence"
METHODS = (
    "path_meanflow",
    "uneven_planner",
    "t_hybrid_astar",
    "neural_astar",
)
DISPLAY_NAMES = {
    "path_meanflow": "Boundary-Constrained Path MeanFlow",
    "uneven_planner": "Uneven Planner",
    "t_hybrid_astar": "T-Hybrid A*",
    "neural_astar": "Neural A*",
}


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    valid = np.asarray(mask) >= 0.5
    seen = np.zeros_like(valid, dtype=bool)
    largest: List[tuple[int, int]] = []
    height, width = valid.shape
    neighbors = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for row, col in np.argwhere(valid):
        row = int(row)
        col = int(col)
        if seen[row, col]:
            continue
        component = []
        stack = [(row, col)]
        seen[row, col] = True
        while stack:
            current_row, current_col = stack.pop()
            component.append((current_row, current_col))
            for row_delta, col_delta in neighbors:
                next_row = current_row + row_delta
                next_col = current_col + col_delta
                if (
                    0 <= next_row < height
                    and 0 <= next_col < width
                    and valid[next_row, next_col]
                    and not seen[next_row, next_col]
                ):
                    seen[next_row, next_col] = True
                    stack.append((next_row, next_col))
        if len(component) > len(largest):
            largest = component
    result = np.zeros_like(valid, dtype=bool)
    if largest:
        rows, cols = zip(*largest)
        result[np.asarray(rows), np.asarray(cols)] = True
    return result


def _corridor_is_valid(
    mask: np.ndarray,
    endpoint_xy: np.ndarray,
    yaw: float,
    *,
    direction: float,
) -> bool:
    corridor = float(SAFETY_COST_CONFIG.endpoint_mask_corridor_meters)
    sample_count = max(2, int(math.ceil(corridor / MAP_RESOLUTION)) + 1)
    distances = np.linspace(0.0, corridor, sample_count, dtype=np.float64)
    heading = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    points = np.asarray(endpoint_xy, dtype=np.float64) + (
        float(direction) * distances[:, None] * heading[None]
    )
    cols = np.floor((points[:, 0] + MAP_CONFIG.half_extent) / MAP_RESOLUTION).astype(int)
    rows = np.floor((points[:, 1] + MAP_CONFIG.half_extent) / MAP_RESOLUTION).astype(int)
    height, width = mask.shape
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    return bool(inside.all() and np.all(np.asarray(mask)[rows, cols] >= 0.5))


def generate_manifest(
    grid_cache: Path,
    *,
    count: int,
    seed: int,
    min_distance_m: float,
    max_distance_m: float,
    boundary_margin_m: float,
    crop_center_xy: Sequence[float] = (0.0, 0.0),
) -> Dict[str, Any]:
    if count <= 0:
        raise ValueError("task count must be positive")
    if not 0.0 < min_distance_m <= max_distance_m:
        raise ValueError("distance bounds must satisfy 0 < min <= max")
    if not 0.0 <= boundary_margin_m < MAP_CONFIG.half_extent:
        raise ValueError("boundary margin is outside the live crop")

    layers = load_live_crop(Path(grid_cache), crop_center_xy=crop_center_xy)
    component = _largest_component(layers["mask"])
    rows, cols = np.nonzero(component)
    local_x = -MAP_CONFIG.half_extent + (cols + 0.5) * MAP_RESOLUTION
    local_y = -MAP_CONFIG.half_extent + (rows + 0.5) * MAP_RESOLUTION
    inside = (
        (np.abs(local_x) <= MAP_CONFIG.half_extent - boundary_margin_m)
        & (np.abs(local_y) <= MAP_CONFIG.half_extent - boundary_margin_m)
    )
    candidates = np.column_stack([local_x[inside], local_y[inside]]).astype(
        np.float64
    )
    if candidates.shape[0] < 2 * count:
        raise ValueError(
            f"only {candidates.shape[0]} candidate cells remain for {count} tasks"
        )

    generator = np.random.default_rng(int(seed))
    used_endpoints = set()
    tasks = []
    attempts = 0
    maximum_attempts = max(10_000, 2_000 * count)
    center = np.asarray(crop_center_xy, dtype=np.float64)
    while len(tasks) < count and attempts < maximum_attempts:
        attempts += 1
        start_index, goal_index = generator.choice(
            candidates.shape[0], size=2, replace=False
        )
        start_index = int(start_index)
        goal_index = int(goal_index)
        if start_index in used_endpoints or goal_index in used_endpoints:
            continue
        start_xy = candidates[start_index]
        goal_xy = candidates[goal_index]
        distance = float(np.linalg.norm(goal_xy - start_xy))
        if distance < min_distance_m or distance > max_distance_m:
            continue
        start_yaw = float(
            math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])
        )
        goal_yaw = float(generator.uniform(-math.pi, math.pi))
        if not _corridor_is_valid(
            layers["mask"], start_xy, start_yaw, direction=1.0
        ):
            continue
        if not _corridor_is_valid(
            layers["mask"], goal_xy, goal_yaw, direction=-1.0
        ):
            continue
        task_id = len(tasks)
        tasks.append(
            {
                "task_id": task_id,
                "start": [
                    float(start_xy[0] + center[0]),
                    float(start_xy[1] + center[1]),
                    start_yaw,
                ],
                "goal": [
                    float(goal_xy[0] + center[0]),
                    float(goal_xy[1] + center[1]),
                    goal_yaw,
                ],
                "endpoint_distance_m": distance,
                "goal_yaw_offset_from_chord_rad": float(
                    math.atan2(
                        math.sin(goal_yaw - start_yaw),
                        math.cos(goal_yaw - start_yaw),
                    )
                ),
            }
        )
        used_endpoints.update((start_index, goal_index))
    if len(tasks) != count:
        raise RuntimeError(
            f"sampled only {len(tasks)} of {count} tasks after {attempts} attempts"
        )

    return {
        "evidence_label": EVIDENCE_LABEL,
        "manifest_version": 1,
        "seed": int(seed),
        "task_count": int(count),
        "grid_cache": str(Path(grid_cache).resolve()),
        "map": layers["metadata"],
        "sampling": {
            "component": "largest_8_connected_valid_component",
            "without_endpoint_reuse": True,
            "min_distance_m": float(min_distance_m),
            "max_distance_m": float(max_distance_m),
            "boundary_margin_m": float(boundary_margin_m),
            "start_orientation": "start_to_goal_chord",
            "goal_orientation": "independent_uniform_wrapped_yaw",
            "endpoint_corridor_m": float(
                SAFETY_COST_CONFIG.endpoint_mask_corridor_meters
            ),
            "goal_yaw_tolerance_rad": float(
                SAFETY_COST_CONFIG.goal_yaw_tolerance_rad
            ),
        },
        "methods": list(METHODS),
        "tasks": tasks,
    }


def plan_manifest(
    manifest_path: Path,
    *,
    method: str,
    output_dir: Path,
    checkpoint: Path,
    source_seed: int,
    device: str | None,
    resume: bool,
) -> Dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    manifest = json.loads(Path(manifest_path).read_text())
    grid_cache = Path(manifest["grid_cache"])
    crop_center = manifest["map"]["crop_center_xy"]
    method_dir = Path(output_dir) / method
    counts = Counter()
    for task_spec in manifest["tasks"]:
        task_id = int(task_spec["task_id"])
        output = method_dir / f"task_{task_id:03d}.json"
        if resume and output.is_file():
            counts["resumed"] += 1
            continue
        try:
            task = build_live_task(
                grid_cache,
                start=np.asarray(task_spec["start"], dtype=np.float32),
                goal=np.asarray(task_spec["goal"], dtype=np.float32),
                task_id=task_id,
                crop_center_xy=crop_center,
            )
            result = plan_live_task(
                method,
                task,
                checkpoint=checkpoint,
                source_seed=source_seed,
                device=device,
            )
            payload = {
                "evidence_label": EVIDENCE_LABEL,
                "task_id": task_id,
                "start": task_spec["start"],
                "goal": task_spec["goal"],
                **_serializable_result(result, crop_center),
            }
        except Exception as error:
            payload = {
                "evidence_label": EVIDENCE_LABEL,
                "task_id": task_id,
                "start": task_spec["start"],
                "goal": task_spec["goal"],
                "method": method,
                "found": False,
                "path": None,
                "failure_reason": "planner_exception",
                "exception_type": type(error).__name__,
                "exception_message": str(error),
            }
        _write_json(output, payload)
        counts["found" if payload.get("found") else "failed"] += 1
        print(
            json.dumps(
                {
                    "method": method,
                    "task_id": task_id,
                    "found": bool(payload.get("found")),
                    "failure_reason": payload.get("failure_reason"),
                    "planning_wall_time_s": payload.get("planning_wall_time_s"),
                }
            ),
            flush=True,
        )
    summary = {
        "evidence_label": EVIDENCE_LABEL,
        "method": method,
        "display_name": DISPLAY_NAMES[method],
        "manifest": str(Path(manifest_path).resolve()),
        "counts": dict(counts),
    }
    _write_json(method_dir / "planning_index.json", summary)
    return summary


def select_setup_valid_manifest(
    candidate_manifest_path: Path,
    setup_results_path: Path,
    *,
    count: int,
) -> Dict[str, Any]:
    candidate_manifest = json.loads(Path(candidate_manifest_path).read_text())
    setup_results = json.loads(Path(setup_results_path).read_text())
    valid_ids = {
        int(result["candidate_task_id"])
        for result in setup_results["tasks"]
        if result.get("valid")
    }
    selected = []
    for candidate in candidate_manifest["tasks"]:
        candidate_id = int(candidate["task_id"])
        if candidate_id not in valid_ids:
            continue
        task = dict(candidate)
        task["candidate_task_id"] = candidate_id
        task["task_id"] = len(selected)
        selected.append(task)
        if len(selected) == int(count):
            break
    if len(selected) != int(count):
        raise ValueError(
            f"only {len(selected)} setup-valid tasks are available; requested {count}"
        )
    result = dict(candidate_manifest)
    result["manifest_version"] = 2
    result["task_count"] = int(count)
    result["candidate_task_count"] = len(candidate_manifest["tasks"])
    result["setup_filter"] = {
        "evidence_label": setup_results.get("evidence_label"),
        "source": str(Path(setup_results_path).resolve()),
        "criteria": setup_results["criteria"],
        "selection": "first_setup_valid_candidates_in_frozen_order",
    }
    result["tasks"] = selected
    return result


def _median(values: Iterable[Any]) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.median(finite)) if finite else None


def _rate(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def summarize_batch(
    manifest_path: Path,
    *,
    plans_dir: Path,
    executions_dir: Path,
) -> Dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text())
    tasks = manifest["tasks"]
    total = len(tasks)
    rows = []
    for method in manifest.get("methods", METHODS):
        plans = []
        executions = []
        for task_spec in tasks:
            task_id = int(task_spec["task_id"])
            plan_path = Path(plans_dir) / method / f"task_{task_id:03d}.json"
            execution_path = (
                Path(executions_dir) / method / f"task_{task_id:03d}.json"
            )
            plans.append(json.loads(plan_path.read_text()) if plan_path.is_file() else None)
            executions.append(
                json.loads(execution_path.read_text()) if execution_path.is_file() else None
            )
        found = sum(bool(plan and plan.get("found")) for plan in plans)
        succeeded = sum(
            bool(execution and execution.get("status") == "succeeded")
            for execution in executions
        )
        attempted = sum(execution is not None for execution in executions)
        attempted_executions = [
            execution for execution in executions if execution is not None
        ]
        move_base_succeeded = sum(
            bool(execution and execution.get("move_base_succeeded"))
            for execution in executions
        )
        endpoint_position_pass = sum(
            bool(execution and execution.get("endpoint_position_pass"))
            for execution in executions
        )
        endpoint_yaw_pass = sum(
            bool(execution and execution.get("endpoint_yaw_pass"))
            for execution in executions
        )
        timed_out = sum(
            bool(execution and execution.get("timed_out")) for execution in executions
        )
        primary_planning_times = [
            (
                plan.get("planner_compute_time_s")
                if plan and plan.get("planner_compute_time_s") is not None
                else plan.get("planning_wall_time_s") if plan else None
            )
            for plan in plans
        ]
        successful_executions = [
            execution
            for execution in executions
            if execution and execution.get("status") == "succeeded"
        ]
        length_ratios = [
            execution["actual_path_length_m"] / execution["reference_path_length_m"]
            for execution in successful_executions
            if execution.get("reference_path_length_m", 0.0) > 0.0
        ]
        rows.append(
            {
                "method": method,
                "display_name": DISPLAY_NAMES.get(method, method),
                "tasks": total,
                "planning_found": found,
                "planning_found_rate": _rate(found, total),
                "execution_attempted": attempted,
                "move_base_success": move_base_succeeded,
                "move_base_success_rate_all_tasks": _rate(move_base_succeeded, total),
                "endpoint_position_pass": endpoint_position_pass,
                "endpoint_position_pass_rate_all_tasks": _rate(
                    endpoint_position_pass, total
                ),
                "endpoint_yaw_pass": endpoint_yaw_pass,
                "endpoint_yaw_pass_rate_all_tasks": _rate(endpoint_yaw_pass, total),
                "execution_success": succeeded,
                "execution_success_rate_all_tasks": _rate(succeeded, total),
                "execution_success_rate_given_path": _rate(succeeded, found),
                "execution_timeouts": timed_out,
                "median_primary_planning_time_s": _median(primary_planning_times),
                "median_planning_wall_time_s": _median(
                    plan.get("planning_wall_time_s") if plan else None for plan in plans
                ),
                "median_map_setup_time_s": _median(
                    plan.get("map_setup_time_s") if plan else None for plan in plans
                ),
                "median_execution_time_s": _median(
                    execution.get("wall_time_s")
                    for execution in successful_executions
                ),
                "median_endpoint_error_m": _median(
                    execution.get("endpoint_error_m") for execution in attempted_executions
                ),
                "median_endpoint_yaw_error_rad": _median(
                    execution.get("endpoint_yaw_error_rad")
                    for execution in attempted_executions
                ),
                "median_tracking_rmse_m": _median(
                    execution.get("tracking_rmse_m")
                    for execution in successful_executions
                ),
                "median_actual_reference_length_ratio": _median(length_ratios),
                "median_max_abs_roll_rad": _median(
                    execution.get("max_abs_roll_rad")
                    for execution in successful_executions
                ),
                "median_max_abs_pitch_rad": _median(
                    execution.get("max_abs_pitch_rad")
                    for execution in successful_executions
                ),
                "planning_failure_reasons": dict(
                    Counter(
                        plan.get("failure_reason", "missing_plan_result")
                        if plan
                        else "missing_plan_result"
                        for plan in plans
                        if not (plan and plan.get("found"))
                    )
                ),
            }
        )
    return {
        "evidence_label": EVIDENCE_LABEL,
        "manifest": str(Path(manifest_path).resolve()),
        "task_count": total,
        "timing_semantics": {
            "primary_planning_time": (
                "planner_compute_time_s when reported, otherwise planning_wall_time_s"
            ),
            "map_setup_time": "reported separately and excluded from primary planning time",
            "execution_time": "move_base action wall time after reset and settle",
        },
        "methods": rows,
    }


def _write_summary_csv(path: Path, summary: Dict[str, Any]) -> None:
    rows = summary["methods"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["planning_failure_reasons"] = json.dumps(
                csv_row["planning_failure_reasons"], sort_keys=True
            )
            writer.writerow(csv_row)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser("manifest")
    manifest_parser.add_argument("--grid-cache", required=True)
    manifest_parser.add_argument("--count", type=int, default=20)
    manifest_parser.add_argument("--seed", type=int, default=DEFAULT_SOURCE_SEED)
    manifest_parser.add_argument("--min-distance-m", type=float, default=4.0)
    manifest_parser.add_argument("--max-distance-m", type=float, default=12.0)
    manifest_parser.add_argument("--boundary-margin-m", type=float, default=1.0)
    manifest_parser.add_argument("--crop-center", type=float, nargs=2, default=(0.0, 0.0))
    manifest_parser.add_argument("--output", required=True)

    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--manifest", required=True)
    plan_parser.add_argument("--method", required=True, choices=METHODS)
    plan_parser.add_argument("--output-dir", required=True)
    plan_parser.add_argument("--checkpoint", default=str(DEFAULT_STAGE2_CHECKPOINT))
    plan_parser.add_argument("--source-seed", type=int, default=DEFAULT_SOURCE_SEED)
    plan_parser.add_argument("--device", default=None)
    plan_parser.add_argument("--resume", action="store_true")

    select_parser = subparsers.add_parser("select-setup-valid")
    select_parser.add_argument("--candidate-manifest", required=True)
    select_parser.add_argument("--setup-results", required=True)
    select_parser.add_argument("--count", type=int, default=20)
    select_parser.add_argument("--output", required=True)

    summary_parser = subparsers.add_parser("summarize")
    summary_parser.add_argument("--manifest", required=True)
    summary_parser.add_argument("--plans-dir", required=True)
    summary_parser.add_argument("--executions-dir", required=True)
    summary_parser.add_argument("--output", required=True)
    summary_parser.add_argument("--csv-output")

    args = parser.parse_args()
    if args.command == "manifest":
        payload = generate_manifest(
            Path(args.grid_cache),
            count=args.count,
            seed=args.seed,
            min_distance_m=args.min_distance_m,
            max_distance_m=args.max_distance_m,
            boundary_margin_m=args.boundary_margin_m,
            crop_center_xy=args.crop_center,
        )
        _write_json(Path(args.output), payload)
        print(json.dumps({key: value for key, value in payload.items() if key != "tasks"}, indent=2))
        return 0
    if args.command == "plan":
        summary = plan_manifest(
            Path(args.manifest),
            method=args.method,
            output_dir=Path(args.output_dir),
            checkpoint=Path(args.checkpoint),
            source_seed=args.source_seed,
            device=args.device,
            resume=args.resume,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "select-setup-valid":
        payload = select_setup_valid_manifest(
            Path(args.candidate_manifest),
            Path(args.setup_results),
            count=args.count,
        )
        _write_json(Path(args.output), payload)
        print(
            json.dumps(
                {key: value for key, value in payload.items() if key != "tasks"},
                indent=2,
            )
        )
        return 0

    summary = summarize_batch(
        Path(args.manifest),
        plans_dir=Path(args.plans_dir),
        executions_dir=Path(args.executions_dir),
    )
    _write_json(Path(args.output), summary)
    if args.csv_output:
        _write_summary_csv(Path(args.csv_output), summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
