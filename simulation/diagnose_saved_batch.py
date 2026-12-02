"""Read-only diagnosis of the saved September simulation and training inputs.

Only the JSON report is written. No model inference, ROS nodes, or training.
"""

import argparse
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from path_meanflow.physics.stability_map import compute_map_yaw_bins
from simulation.live_planning import load_live_crop


def diagnose(root):
    batch = root / "simulation/ros_ws/runtime/preliminary_map_my_yaw_setup_v2_20260901"
    plans = root / "simulation/ros_ws/runtime/preliminary_map_my_yaw_20260901/plans"
    manifest = json.loads((batch / "manifest.json").read_text())
    layers = load_live_crop(Path(manifest["grid_cache"]))
    slope = np.arccos(np.clip(layers["normals"][..., 2], -1, 1))
    # These constants are the audited active source values, not new settings.
    training_all_yaw = math.atan(8 / 15)
    cap_full_penalty = math.atan(math.hypot(9, 12) / 35)
    result = {
        "evidence_label": "saved_simulation_contract_diagnostic_not_causal_ablation",
        "manifest": str(batch / "manifest.json"),
        "kinematic_geometry": {
            "urdf_track_m": 0.58306,
            "plugin_wheel_separation_m": 4.0,
            "ideal_no_slip_angular_gain": 4.0 / 0.58306,
            "interpretation": "Ideal gain only; skid-steer contact changes actual gain.",
        },
        "stability_model_comparison": {
            "training_h_short_long": [15, 8, 15],
            "cap_h_short_long": [35, 9, 12],
            "training_all_yaw_slope_upper_deg": math.degrees(training_all_yaw),
            "cap_full_penalty_slope_lower_deg": math.degrees(cap_full_penalty),
            "interpretation": "CAP geometric penalty region, not a hard rejection gate.",
        },
        "methods": {},
    }
    for method in manifest["methods"]:
        failures = []
        all_omega = []
        affected = []
        mask_pass = []
        curvature_pass = []
        speed_conflicts = []
        for spec in manifest["tasks"]:
            filename = f"task_{spec['task_id']:03d}.json"
            plan = json.loads((plans / method / filename).read_text())
            if not plan["found"]:
                continue
            execution = json.loads((batch / "executions" / method / filename).read_text())
            xy = np.asarray(plan["path"], dtype=float)[:, :2]
            cols = np.floor((xy[:, 0] + 10) / 0.2).astype(int)
            rows = np.floor((xy[:, 1] + 10) / 0.2).astype(int)
            inside = (rows >= 0) & (rows < 100) & (cols >= 0) & (cols < 100)
            valid = np.zeros(len(xy), dtype=bool)
            valid[inside] = layers["mask"][rows[inside], cols[inside]] >= 0.5
            mask_pass.append(bool(valid.all()))
            sampled_slope = slope[np.clip(rows, 0, 99), np.clip(cols, 0, 99)]
            conflict = inside & (sampled_slope > cap_full_penalty) & (
                sampled_slope < training_all_yaw
            )
            if conflict.any():
                affected.append({"task_id": spec["task_id"], "sample_count": int(conflict.sum())})
            if plan.get("curvature") is not None:
                kappa = np.abs(plan["curvature"])
                curvature_pass.append(bool(np.max(kappa) <= 2.1))
                distance_sq = ((xy - np.asarray(spec["goal"][:2])) ** 2).sum(1)
                # Active CAP raises small speeds to >=0.3 outside this zone.
                speed_conflict = (distance_sq > 1.2) & (kappa > 0.1 / 0.3)
                if speed_conflict.any():
                    speed_conflicts.append({"task_id": spec["task_id"], "sample_count": int(speed_conflict.sum())})
            samples = execution["samples"]
            actual = np.asarray([[s["x"], s["y"]] for s in samples])
            goal = np.asarray(spec["goal"])
            distances = np.linalg.norm(actual - goal[:2], axis=1)
            yaw_delta = np.asarray([s["yaw"] for s in samples]) - goal[2]
            yaw_error = np.abs(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta)))
            omega = np.asarray([abs(s["angular_z"]) for s in samples])
            all_omega.extend(omega.tolist())
            if execution["status"] != "succeeded":
                failures.append({
                    "task_id": spec["task_id"],
                    "ever_position_pass": bool((distances <= 0.35).any()),
                    "ever_position_and_yaw_pass": bool(((distances <= 0.35) & (yaw_error <= 0.35)).any()),
                    "reached_position_then_left": bool((distances <= 0.35).any() and execution["endpoint_error_m"] > 0.35),
                    "minimum_endpoint_distance_m": float(distances.min()),
                    "final_endpoint_distance_m": execution["endpoint_error_m"],
                    "actual_reference_length_ratio": execution["actual_path_length_m"] / execution["reference_path_length_m"],
                })
        result["methods"][method] = {
            "executed": len(mask_pass),
            "failed": len(failures),
            "failed_ever_position_pass": sum(f["ever_position_pass"] for f in failures),
            "failed_ever_position_and_yaw_pass": sum(f["ever_position_and_yaw_pass"] for f in failures),
            "failed_reached_position_then_left": sum(f["reached_position_then_left"] for f in failures),
            "failed_median_actual_reference_length_ratio": float(np.median([f["actual_reference_length_ratio"] for f in failures])),
            "measured_abs_omega_p50_p95_max_radps": np.quantile(all_omega, [0.5, 0.95, 1]).tolist(),
            "reference_point_mask_pass": sum(mask_pass),
            "reference_dense_curvature_pass": sum(curvature_pass) if curvature_pass else None,
            "stability_model_conflict_tasks": affected,
            "nominal_command_speed_curvature_conflict_tasks": speed_conflicts,
            "failures": failures,
        }

    # Read exclusively the already-declared training environments.
    metadata = json.loads((root / "data/path_meanflow_uav_canonical_mgda_sgd/stage1_method.json").read_text())
    grouped = defaultdict(list)
    for name in metadata["train_environments"]:
        with (root / "data/stage1_combined/train" / name / "map.p").open("rb") as handle:
            payload = pickle.load(handle)
        normals = np.asarray(payload["tensor"])[..., 1:4]
        valid = np.isfinite(normals).all(-1) & (np.linalg.norm(normals, axis=-1) > 1e-6)
        if "mask" in payload:
            valid &= np.asarray(payload["mask"]).reshape(valid.shape) > 0.5
        grouped[name.split("_env")[0]].append(normals[valid])
    result["training_normal_sign"] = {}
    for group, arrays in grouped.items():
        values = np.concatenate(arrays)
        result["training_normal_sign"][group] = {
            "training_environment_count": len(arrays),
            "valid_pixel_count": len(values),
            "negative_nz_fraction": float((values[:, 2] < 0).mean()),
        }
    live = layers["normals"][layers["mask"] >= 0.5]
    result["simulation_negative_nz_fraction"] = float((live[:, 2] < 0).mean())
    stage2 = json.loads((root / "data/path_meanflow_uav_canonical_mgda_sgd/stage2_method.json").read_text())
    split = stage2["environment_split"]
    train_root = Path(split["train_data_root"]) / split["train_split"]
    matches = 0
    torch.set_num_threads(2)
    for name in stage2["train_environments"]:
        with (train_root / name / "map.p").open("rb") as handle:
            normals = np.asarray(pickle.load(handle)["tensor"])[..., 1:4]
        with np.load(train_root / name / "stability_map.npz") as cached:
            saved = cached["yaw_stability"]
        fresh = compute_map_yaw_bins(
            normals[..., 0], normals[..., 1], normals[..., 2], yaw_bins=saved.shape[-1]
        ).numpy()
        matches += int(np.array_equal(saved, fresh))
    result["stage2_training_cache_comparison"] = {
        "environment_count": len(stage2["train_environments"]),
        "exact_matches_to_current_h15_model": matches,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = diagnose(Path(__file__).resolve().parents[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({method: {k: v for k, v in row.items() if k not in {"failures", "stability_model_conflict_tasks", "nominal_command_speed_curvature_conflict_tasks"}} for method, row in payload["methods"].items()}, indent=2))
