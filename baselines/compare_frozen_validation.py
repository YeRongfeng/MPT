"""Compare paired baseline records on one frozen validation task set."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np


BOOLEAN_METRICS = {
    "found_rate": "found",
    "feasible_at_1": "strict_valid",
    "forbidden_pass": "forbidden_region_ok",
    "stability_pass": "stability_ok",
    "curvature_pass": "curvature_ok",
    "yaw_pass": "endpoint_yaw_ok",
}
PROTOCOL_FIELDS = (
    "dataFolder",
    "split",
    "mask_mode",
    "p_mask",
    "mask_seed",
    "environment_selection",
    "environments",
    "stability_map_root",
)
MPT_KEY = "boundary_constrained_path_meanflow"
MPT_PRETRAINING_KEY = "boundary_constrained_path_meanflow_pretraining"
UNEVEN_FULL_KEY = "uneven_planner_full_observation"
UNEVEN_PARTIAL_KEY = "uneven_planner_partial_observation"
T_HYBRID_KEY = "t_hybrid_astar"


def _task_key(record: Dict[str, Any]) -> Tuple[str, int]:
    return str(record["environment"]), int(record["path_id"])


def _record_index(payload: Dict[str, Any]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    result = {_task_key(record): record for record in payload["records"]}
    if len(result) != len(payload["records"]):
        raise ValueError("evaluation result contains duplicate task keys")
    return result


def _summary(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    records = list(records)
    if not records:
        raise ValueError("cannot summarize an empty record set")
    result: Dict[str, Any] = {"count": len(records)}
    for output_name, record_name in BOOLEAN_METRICS.items():
        result[output_name] = float(
            np.mean([bool(record.get(record_name, False)) for record in records])
        )
    times = np.asarray(
        [float(record["planning_time_s"]) for record in records], dtype=np.float64
    )
    result["mean_planning_time_s"] = float(times.mean())
    result["p95_planning_time_s"] = float(np.quantile(times, 0.95))
    found_times = [
        float(record["planning_time_s"])
        for record in records
        if record.get("found") and "planning_time_s" in record
    ]
    result["mean_planning_time_found_s"] = (
        float(np.mean(found_times)) if found_times else None
    )
    end_to_end = [
        float(record["end_to_end_time_s"])
        for record in records
        if "end_to_end_time_s" in record
    ]
    map_setup = [
        float(record["map_setup_time_s"])
        for record in records
        if "map_setup_time_s" in record
    ]
    result["mean_end_to_end_time_s"] = (
        float(np.mean(end_to_end)) if end_to_end else None
    )
    result["mean_map_setup_time_s"] = (
        float(np.mean(map_setup)) if map_setup else None
    )
    feasible_lengths = [
        float(record["path_length_m"])
        for record in records
        if bool(record.get("strict_valid", False)) and "path_length_m" in record
    ]
    result["mean_feasible_length_m"] = (
        float(np.mean(feasible_lengths)) if feasible_lengths else None
    )
    return result


def _environment_bootstrap_delta(
    before: Dict[Tuple[str, int], Dict[str, Any]],
    after: Dict[Tuple[str, int], Dict[str, Any]],
    *,
    metric: str,
    seed: int,
    repeats: int,
) -> Dict[str, float]:
    by_environment: Dict[str, list[float]] = defaultdict(list)
    for key in before:
        by_environment[key[0]].append(
            float(bool(after[key].get(metric, False)))
            - float(bool(before[key].get(metric, False)))
        )
    environments = sorted(by_environment)
    sums = np.asarray(
        [sum(by_environment[name]) for name in environments], dtype=np.float64
    )
    counts = np.asarray(
        [len(by_environment[name]) for name in environments], dtype=np.float64
    )
    rng = np.random.default_rng(int(seed))
    samples = rng.integers(0, len(environments), size=(int(repeats), len(environments)))
    bootstrap = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    point = float(sums.sum() / counts.sum())
    return {
        "point_delta": point,
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "bootstrap_unit": "environment",
        "bootstrap_repeats": int(repeats),
        "bootstrap_seed": int(seed),
    }


def _paired_comparison(
    before: Dict[Tuple[str, int], Dict[str, Any]],
    after: Dict[Tuple[str, int], Dict[str, Any]],
    *,
    seed: int,
    repeats: int,
) -> Dict[str, Any]:
    transitions = {
        "both_infeasible": 0,
        "infeasible_to_feasible": 0,
        "feasible_to_infeasible": 0,
        "both_feasible": 0,
    }
    for key in before:
        first = bool(before[key].get("strict_valid", False))
        second = bool(after[key].get("strict_valid", False))
        transition = {
            (False, False): "both_infeasible",
            (False, True): "infeasible_to_feasible",
            (True, False): "feasible_to_infeasible",
            (True, True): "both_feasible",
        }[(first, second)]
        transitions[transition] += 1

    metric_deltas = {}
    for output_name, record_name in BOOLEAN_METRICS.items():
        metric_deltas[output_name] = float(
            np.mean(
                [
                    float(bool(after[key].get(record_name, False)))
                    - float(bool(before[key].get(record_name, False)))
                    for key in before
                ]
            )
        )
    return {
        "task_count": len(before),
        "metric_deltas": metric_deltas,
        "strict_transitions": transitions,
        "feasible_at_1_environment_bootstrap": _environment_bootstrap_delta(
            before,
            after,
            metric="strict_valid",
            seed=seed,
            repeats=repeats,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neural-astar", type=Path, required=True)
    parser.add_argument("--pretraining", type=Path)
    parser.add_argument(
        "--mpt",
        type=Path,
        help="Boundary-Constrained Path MeanFlow validation candidate",
    )
    parser.add_argument(
        "--uneven-full",
        type=Path,
        help="Uneven Planner with full terrain observation",
    )
    parser.add_argument(
        "--uneven-partial",
        type=Path,
        help="Uneven Planner with the frozen partial point cloud",
    )
    parser.add_argument(
        "--t-hybrid",
        type=Path,
        help="T-Hybrid A* with the frozen partial observation",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    parser.add_argument("--bootstrap-repeats", type=int, default=10000)
    args = parser.parse_args()

    if (
        args.pretraining is None
        and args.mpt is None
        and args.uneven_full is None
        and args.uneven_partial is None
        and args.t_hybrid is None
    ):
        parser.error("at least one comparison result is required")

    paths = {"neural_astar": args.neural_astar}
    if args.pretraining is not None:
        paths[MPT_PRETRAINING_KEY] = args.pretraining
    if args.mpt is not None:
        paths[MPT_KEY] = args.mpt
    if args.uneven_full is not None:
        paths[UNEVEN_FULL_KEY] = args.uneven_full
    if args.uneven_partial is not None:
        paths[UNEVEN_PARTIAL_KEY] = args.uneven_partial
    if args.t_hybrid is not None:
        paths[T_HYBRID_KEY] = args.t_hybrid
    payloads = {
        name: json.loads(path.read_text()) for name, path in paths.items()
    }
    reference = payloads["neural_astar"]
    for name, payload in payloads.items():
        if payload.get("invalidated") is True:
            raise ValueError(f"invalidated evaluation result for {name}")
        if payload.get("complete") is False:
            raise ValueError(f"incomplete evaluation result for {name}")
        if payload.get("expected_task_count") is not None and int(
            payload["expected_task_count"]
        ) != len(payload.get("records", [])):
            raise ValueError(f"task denominator mismatch for {name}")
        for field in PROTOCOL_FIELDS:
            if name == UNEVEN_FULL_KEY and field in {
                "mask_mode",
                "p_mask",
            }:
                continue
            if payload.get(field) != reference.get(field):
                raise ValueError(f"protocol mismatch for {name}: {field}")
    if UNEVEN_FULL_KEY in payloads:
        uneven = payloads[UNEVEN_FULL_KEY]
        if uneven.get("mask_mode") != "full":
            raise ValueError("Uneven Planner full-observation row must use full input")
        if any(
            record.get("input")
            != "full_elevation_pcd_uneven_planner_ros_chain"
            for record in uneven.get("records", [])
        ):
            raise ValueError("Uneven Planner full-observation provenance changed")
    if UNEVEN_PARTIAL_KEY in payloads:
        uneven = payloads[UNEVEN_PARTIAL_KEY]
        if uneven.get("mask_mode") != "partial":
            raise ValueError("Uneven Planner partial-observation row must use partial input")
        if any(
            record.get("input")
            != "partial_elevation_pcd_uneven_planner_ros_chain"
            for record in uneven.get("records", [])
        ):
            raise ValueError("Uneven Planner partial-observation provenance changed")
    if T_HYBRID_KEY in payloads:
        t_hybrid = payloads[T_HYBRID_KEY]
        if t_hybrid.get("mask_mode") != "partial":
            raise ValueError("T-Hybrid A* row must use partial observation")
        if any(
            record.get("input") != "ros_occupancy_and_terrain_voxels"
            for record in t_hybrid.get("records", [])
        ):
            raise ValueError("T-Hybrid A* provenance changed")

    indices = {name: _record_index(payload) for name, payload in payloads.items()}
    reference_keys = set(indices["neural_astar"])
    for name, index in indices.items():
        if set(index) != reference_keys:
            raise ValueError(f"task-key mismatch for {name}")

    domains: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for domain in ("dataset1", "desert", "forest"):
        domains[domain] = {}
        for name, index in indices.items():
            records = [
                record
                for (environment, _), record in index.items()
                if environment.startswith(f"{domain}_env")
            ]
            domains[domain][name] = _summary(records)

    evidence_label = {"neural_astar": "validation"}
    paired = {}
    if MPT_PRETRAINING_KEY in indices:
        evidence_label[MPT_PRETRAINING_KEY] = "validation_established_method"
        paired["mpt_pretraining_minus_neural_astar"] = _paired_comparison(
            indices["neural_astar"],
            indices[MPT_PRETRAINING_KEY],
            seed=args.bootstrap_seed,
            repeats=args.bootstrap_repeats,
        )
    if MPT_KEY in indices:
        evidence_label[MPT_KEY] = (
            "validation_diagnostic_not_admitted"
        )
        paired["mpt_minus_neural_astar"] = _paired_comparison(
            indices["neural_astar"],
            indices[MPT_KEY],
            seed=args.bootstrap_seed,
            repeats=args.bootstrap_repeats,
        )
        if MPT_PRETRAINING_KEY in indices:
            paired["mpt_minus_pretraining"] = _paired_comparison(
                indices[MPT_PRETRAINING_KEY],
                indices[MPT_KEY],
                seed=args.bootstrap_seed,
                repeats=args.bootstrap_repeats,
            )
    if UNEVEN_FULL_KEY in indices:
        evidence_label[UNEVEN_FULL_KEY] = (
            "validation_privileged_baseline"
        )
        paired["uneven_full_minus_neural_astar"] = _paired_comparison(
            indices["neural_astar"],
            indices[UNEVEN_FULL_KEY],
            seed=args.bootstrap_seed,
            repeats=args.bootstrap_repeats,
        )
        if MPT_KEY in indices:
            paired["mpt_minus_uneven_full"] = _paired_comparison(
                indices[UNEVEN_FULL_KEY],
                indices[MPT_KEY],
                seed=args.bootstrap_seed,
                repeats=args.bootstrap_repeats,
            )
    if UNEVEN_PARTIAL_KEY in indices:
        evidence_label[UNEVEN_PARTIAL_KEY] = "validation_baseline"
        paired["uneven_partial_minus_neural_astar"] = _paired_comparison(
            indices["neural_astar"],
            indices[UNEVEN_PARTIAL_KEY],
            seed=args.bootstrap_seed,
            repeats=args.bootstrap_repeats,
        )
        if MPT_KEY in indices:
            paired["mpt_minus_uneven_partial"] = _paired_comparison(
                indices[UNEVEN_PARTIAL_KEY],
                indices[MPT_KEY],
                seed=args.bootstrap_seed,
                repeats=args.bootstrap_repeats,
            )
        if UNEVEN_FULL_KEY in indices:
            paired["uneven_partial_minus_uneven_full"] = _paired_comparison(
                indices[UNEVEN_FULL_KEY],
                indices[UNEVEN_PARTIAL_KEY],
                seed=args.bootstrap_seed,
                repeats=args.bootstrap_repeats,
            )
    if T_HYBRID_KEY in indices:
        evidence_label[T_HYBRID_KEY] = "validation_baseline"
        paired["t_hybrid_minus_neural_astar"] = _paired_comparison(
            indices["neural_astar"],
            indices[T_HYBRID_KEY],
            seed=args.bootstrap_seed,
            repeats=args.bootstrap_repeats,
        )
        if MPT_KEY in indices:
            paired["mpt_minus_t_hybrid"] = _paired_comparison(
                indices[T_HYBRID_KEY],
                indices[MPT_KEY],
                seed=args.bootstrap_seed,
                repeats=args.bootstrap_repeats,
            )

    comparison = {
        "evidence_label": evidence_label,
        "method_display_name": {
            name: {
                "neural_astar": "Neural A*",
                MPT_PRETRAINING_KEY: "Boundary-Constrained Path MeanFlow",
                MPT_KEY: "Boundary-Constrained Path MeanFlow",
                UNEVEN_FULL_KEY: "Uneven Planner",
                UNEVEN_PARTIAL_KEY: "Uneven Planner",
                T_HYBRID_KEY: "T-Hybrid A*",
            }[name]
            for name in payloads
        },
        "configuration": {
            name: {
                "neural_astar": "partial observation",
                MPT_PRETRAINING_KEY: "pretraining checkpoint, partial observation",
                MPT_KEY: "PMTA checkpoint, partial observation",
                UNEVEN_FULL_KEY: "full observation",
                UNEVEN_PARTIAL_KEY: "partial point-cloud observation",
                T_HYBRID_KEY: "partial observation",
            }[name]
            for name in payloads
        },
        "protocol": {field: reference.get(field) for field in PROTOCOL_FIELDS},
        "deployment_information": {
            name: {
                "mask_mode": payload.get("mask_mode"),
                "p_mask": payload.get("p_mask"),
                "privileged_full_terrain": name == UNEVEN_FULL_KEY,
            }
            for name, payload in payloads.items()
        },
        "task_count": len(reference_keys),
        "environment_count": len(reference["environments"]),
        "overall": {
            name: _summary(index.values()) for name, index in indices.items()
        },
        "by_domain": domains,
        "paired": paired,
        "source_files": {name: str(path) for name, path in paths.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
