"""Run reproduced baselines on Path MeanFlow tasks with the shared evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from path_meanflow.config import discover_environments
from path_meanflow.perception.uav_survey import SURVEY_SEMANTICS
from baselines.common import (
    evaluate_xy_path,
    infeasible_result,
    make_task,
    summarize_records,
    timed,
)


def _path_ids(env_dir: Path, limit: int) -> List[int]:
    names = sorted(env_dir.glob("path_*.p"))
    ids = [int(path.stem.split("_")[1]) for path in names]
    ids.sort()
    if limit > 0:
        return ids[: int(limit)]
    return ids


def _checkpoint_environment_names(
    checkpoint: Path,
    split_key: str,
    available: Sequence[str],
) -> List[str]:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"environment-list checkpoint is missing: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("environment-list checkpoint must contain a dictionary")
    environment_split = payload.get("environment_split")
    if not isinstance(environment_split, dict):
        raise ValueError("checkpoint does not contain environment_split")
    names = environment_split.get(str(split_key))
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(
            f"checkpoint environment_split has no non-empty {split_key!r} list"
        )
    selected = [str(name) for name in names]
    if len(selected) != len(set(selected)):
        raise ValueError(f"checkpoint environment_split[{split_key!r}] has duplicates")
    missing = sorted(set(selected) - set(str(name) for name in available))
    if missing:
        raise ValueError(
            "checkpoint environments are missing from the evaluation split: "
            + ", ".join(missing)
        )
    return selected


def _evaluation_payload(
    args,
    *,
    environment_selection,
    environments,
    records,
    expected_task_count,
    complete,
) -> Dict[str, Any]:
    return {
        "method": args.method,
        "scoring_protocol": "forward_xy_absolute_curvature_endpoint_pose_v2",
        "dataFolder": str(args.dataFolder),
        "split": args.split,
        "mask_mode": args.mask_mode,
        "observation_semantics": SURVEY_SEMANTICS,
        "p_mask": args.p_mask,
        "mask_seed": args.mask_seed,
        "planner_checkpoint": args.checkpoint,
        "stability_map_root": args.stability_map_root,
        "environment_selection": environment_selection,
        "environments": environments,
        "expected_task_count": int(expected_task_count),
        "task_shard_count": int(getattr(args, "task_shard_count", 1)),
        "task_shard_index": int(getattr(args, "task_shard_index", 0)),
        "complete": bool(complete),
        "summary": summarize_records(records),
        "records": records,
    }


def _write_evaluation_payload(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = json.loads(json.dumps(payload, default=str))
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serializable, indent=2))
    temporary.replace(path)


def _resume_records(path: Path, expected: Dict[str, Any]) -> List[Dict[str, Any]]:
    payload = json.loads(Path(path).read_text())
    protocol_keys = (
        "method",
        "scoring_protocol",
        "dataFolder",
        "split",
        "mask_mode",
        "observation_semantics",
        "p_mask",
        "mask_seed",
        "planner_checkpoint",
        "stability_map_root",
        "environment_selection",
        "environments",
        "expected_task_count",
        "task_shard_count",
        "task_shard_index",
    )
    for key in protocol_keys:
        if payload.get(key) != expected.get(key):
            raise ValueError(
                f"Cannot resume evaluation: protocol differs for {key}"
            )
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Cannot resume evaluation: records must be a list")
    return records


def _plan_one(method: str, task, args) -> Dict[str, Any]:
    if method in {"path_meanflow_stage1", "path_meanflow_stage2"}:
        from baselines.path_meanflow import plan_path_meanflow

        checkpoint = args.checkpoint
        if not checkpoint:
            checkpoint = (
                "data/path_meanflow/stage1_best.pth"
                if method.endswith("stage1")
                else "data/path_meanflow/stage2_best.pth"
            )
        return plan_path_meanflow(
            task,
            checkpoint=checkpoint,
            source_seed=args.mask_seed,
        )
    if method == "t_hybrid":
        from baselines.t_hybrid import plan_t_hybrid

        return plan_t_hybrid(task)
    if method == "uneven":
        from baselines.uneven import plan_uneven

        return plan_uneven(
            task,
            mask_mode=args.mask_mode,
            mask_seed=args.mask_seed,
            p_mask=args.p_mask,
        )
    if method == "neural_astar":
        from baselines.neural_astar import DEFAULT_CHECKPOINT, plan_neural_astar

        return plan_neural_astar(
            task,
            checkpoint=args.checkpoint or DEFAULT_CHECKPOINT,
        )
    raise ValueError(f"unknown method {method}")


def run_method(args, *, progress_output: Optional[Path] = None) -> Dict[str, Any]:
    split_dir = Path(args.dataFolder) / args.split
    available_environments = discover_environments(split_dir)
    environment_selection: Dict[str, Any] = {"source": "directory"}
    if args.environment_list_checkpoint:
        environments = _checkpoint_environment_names(
            Path(args.environment_list_checkpoint),
            args.environment_list_key,
            available_environments,
        )
        environment_selection = {
            "source": "checkpoint",
            "checkpoint": str(args.environment_list_checkpoint),
            "key": str(args.environment_list_key),
        }
    else:
        environments = list(available_environments)
    if args.environments > 0:
        environments = environments[: int(args.environments)]
    environment_selection["count"] = len(environments)
    path_ids_by_environment = {
        env_name: _path_ids(
            split_dir / env_name,
            args.paths_per_env,
        )
        for env_name in environments
    }
    task_shard_count = int(getattr(args, "task_shard_count", 1))
    task_shard_index = int(getattr(args, "task_shard_index", 0))
    if task_shard_count < 1:
        raise ValueError("task_shard_count must be at least 1")
    if not 0 <= task_shard_index < task_shard_count:
        raise ValueError("task_shard_index must be in [0, task_shard_count)")
    ordered_task_keys = [
        (env_name, int(path_id))
        for env_name in environments
        for path_id in path_ids_by_environment[env_name]
    ]
    selected_task_keys = set(
        ordered_task_keys[task_shard_index::task_shard_count]
    )
    path_ids_by_environment = {
        env_name: [
            path_id
            for path_id in path_ids
            if (env_name, int(path_id)) in selected_task_keys
        ]
        for env_name, path_ids in path_ids_by_environment.items()
    }
    expected_keys = {
        (env_name, int(path_id))
        for env_name, path_ids in path_ids_by_environment.items()
        for path_id in path_ids
    }
    expected_task_count = len(expected_keys)
    empty_payload = _evaluation_payload(
        args,
        environment_selection=environment_selection,
        environments=environments,
        records=[],
        expected_task_count=expected_task_count,
        complete=False,
    )
    records: List[Dict[str, Any]] = []
    if bool(getattr(args, "resume", False)) and progress_output is not None:
        if Path(progress_output).is_file():
            records = _resume_records(progress_output, empty_payload)
    completed_keys = {
        (str(record["environment"]), int(record["path_id"]))
        for record in records
    }
    if len(completed_keys) != len(records):
        raise ValueError("Cannot resume evaluation: duplicate task records")
    unexpected = sorted(completed_keys - expected_keys)
    if unexpected:
        raise ValueError(
            f"Cannot resume evaluation: unexpected task records {unexpected}"
        )
    if completed_keys:
        print(
            f"resuming {args.method}: {len(completed_keys)}/"
            f"{expected_task_count} tasks complete"
        )
    checkpoint_every = max(1, int(getattr(args, "checkpoint_every", 10)))
    new_records_since_checkpoint = 0
    for env_name in environments:
        env_dir = split_dir / env_name
        for path_id in path_ids_by_environment[env_name]:
            task_key = (env_name, int(path_id))
            if task_key in completed_keys:
                continue
            task = make_task(
                env_dir,
                path_id,
                mask_mode=args.mask_mode,
                mask_seed=args.mask_seed,
                p_mask=args.p_mask,
                stability_map_root=(
                    Path(args.stability_map_root)
                    if args.stability_map_root
                    else None
                ),
            )
            planned, elapsed = timed(lambda: _plan_one(args.method, task, args))
            planning_time = float(planned.get("planner_compute_time_s", elapsed))
            record: Dict[str, Any] = {
                "method": args.method,
                "environment": env_name,
                "path_id": int(path_id),
                "mask_mode": args.mask_mode,
                "planning_time_s": planning_time,
                "timing_scope": (
                    "planner_compute"
                    if "planner_compute_time_s" in planned
                    else "adapter_wall_clock"
                ),
                "found": planned["found"],
                "expansions": planned["expansions"],
                "input": planned["input"],
            }
            if "planner_compute_time_s" in planned:
                record["end_to_end_time_s"] = float(elapsed)
            if "map_setup_time_s" in planned:
                record["map_setup_time_s"] = float(planned["map_setup_time_s"])
            if "observation_fraction" in planned:
                record["observation_fraction"] = float(
                    planned["observation_fraction"]
                )
            if "diagnostic_tail" in planned:
                record["diagnostic_tail"] = str(planned["diagnostic_tail"])
            if not planned["found"] or planned["path"] is None:
                record.update(infeasible_result(planned["failure_reason"] or "no_path"))
            else:
                metrics = evaluate_xy_path(
                    planned["path"],
                    task,
                    curvature=planned.get("curvature"),
                    endpoint_tangent_yaw=planned.get("endpoint_tangent_yaw"),
                )
                record.update(metrics)
            records.append(record)
            completed_keys.add(task_key)
            new_records_since_checkpoint += 1
            print(
                f"{args.method} {env_name} path_{path_id}: "
                f"found={record['found']} strict={record.get('strict_valid')} "
                f"planner_time={planning_time:.3f}s end_to_end={elapsed:.3f}s"
            )
            if (
                progress_output is not None
                and new_records_since_checkpoint >= checkpoint_every
            ):
                partial = _evaluation_payload(
                    args,
                    environment_selection=environment_selection,
                    environments=environments,
                    records=records,
                    expected_task_count=expected_task_count,
                    complete=False,
                )
                _write_evaluation_payload(progress_output, partial)
                new_records_since_checkpoint = 0
    return _evaluation_payload(
        args,
        environment_selection=environment_selection,
        environments=environments,
        records=records,
        expected_task_count=expected_task_count,
        complete=len(records) == expected_task_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=[
            "uneven",
            "t_hybrid",
            "neural_astar",
            "path_meanflow_stage1",
            "path_meanflow_stage2",
        ],
        required=True,
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--dataFolder", default="data/datasets/forest_20m_pcseg")
    parser.add_argument("--split", default="val")
    parser.add_argument("--environments", type=int, default=2)
    parser.add_argument("--paths-per-env", type=int, default=4)
    parser.add_argument("--environment-list-checkpoint", default=None)
    parser.add_argument(
        "--environment-list-key",
        choices=["train", "validation"],
        default="validation",
    )
    parser.add_argument("--stability-map-root", default=None)
    parser.add_argument(
        "--mask-mode",
        choices=["partial", "full", "stage2_independent"],
        default="partial",
    )
    parser.add_argument("--p_mask", type=float, default=1.0)
    parser.add_argument("--mask-seed", type=int, default=20260817)
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--task-shard-count", type=int, default=1)
    parser.add_argument("--task-shard-index", type=int, default=0)
    args = parser.parse_args()
    out = (
        Path(args.output)
        if args.output
        else Path(__file__).resolve().parent
        / "evaluation_results"
        / f"{args.method}_{args.split}_{args.mask_mode}_smoke.json"
    )
    payload = run_method(args, progress_output=out)
    _write_evaluation_payload(out, payload)
    print(json.dumps(payload["summary"], indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
