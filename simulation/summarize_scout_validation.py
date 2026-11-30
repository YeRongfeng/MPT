"""Summarize the bounded Scout data-compatibility and execution diagnostics."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def motion_summary(payload):
    grouped = defaultdict(list)
    for row in payload["trials"]:
        grouped[row["case"]].append(row)
    return {case: {
        "trials": len(rows),
        "median_v_mps": float(np.median([r["median_actual_v"] for r in rows])),
        "median_omega_radps": float(np.median([r["median_actual_omega"] for r in rows])),
        "median_stop_distance_m": float(np.median([r["stop_distance_m"] for r in rows])),
    } for case, rows in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.results_dir
    read = lambda name: json.loads((directory / name).read_text())
    offline = read("offline_results.json")
    slopes = read("slope_results.json")
    replay = read("replay_paused_reset/slow_replay_results.json")
    slope_groups = defaultdict(list)
    for row in slopes["trials"]:
        slope_groups[row["angle_deg"]].append(row)
    slope_summary = {angle: {
        "trials": len(rows),
        "overturned_before_platform_edge": sum(any(s["normal_alignment"] < 0 and s["tangent_drift_m"] < 3.2 for s in r["samples"]) for r in rows),
        "drift_over_half_meter": sum(r["max_tangent_drift_m"] > .5 for r in rows),
        "outside_platform_center_region": sum(r["max_tangent_drift_m"] > 3.2 for r in rows),
        "median_drift_m": float(np.median([r["max_tangent_drift_m"] for r in rows])),
    } for angle, rows in slope_groups.items()}
    replay_groups = defaultdict(list)
    for row in replay["trials"]:
        replay_groups[row["task_id"]].append(row)
    replay_summary = {task: {
        "attempts": len(rows), "valid_starts": sum(r["status"] != "invalid_start" for r in rows),
        "successes": sum(r["status"] == "succeeded" for r in rows),
        "statuses": [r["status"] for r in rows],
        "median_time_s": float(np.median([r["wall_time_s"] for r in rows if "wall_time_s" in r])) if any("wall_time_s" in r for r in rows) else None,
        "final_position_errors_m": [r["final_distance_m"] for r in rows if "final_distance_m" in r],
        "final_yaw_errors_rad": [r["final_yaw_error_rad"] for r in rows if "final_yaw_error_rad" in r],
    } for task, rows in replay_groups.items()}
    result = {"evidence_label": "bounded_Scout_compatibility_diagnostic_not_formal_method_comparison",
              "geometry": offline["geometry"], "training_expert_plane_stability": offline["expert_summary"],
              "saved_reference_plane_stability": {m: {"count": len(rows), "passed": sum(r['plane_stability_pass'] for r in rows)} for m, rows in offline["saved_references"].items()},
              "drive_original": motion_summary(read("drive_results.json")),
              "drive_geometric_track": motion_summary(read("drive_results_geometric.json")),
              "slope_tests": slope_summary, "reference_replay": replay_summary,
              "footprint_proxy": read("footprint_results.json"),
              "limitations": ["Plane stability ignores rough-contact dynamics and slip.",
                              "Footprint flags are conservative raster conflicts, not measured 3D collisions.",
                              "Replay uses a different controller and 180-second timeout, so is not a fair success-rate comparison to historical 60-second CAP.",
                              "The first unpaused-reset replay was interrupted and includes invalid starts; excluded from valid replay results."]}
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    root = Path(__file__).resolve().parents[1]
    plans = root / "simulation/ros_ws/runtime/preliminary_map_my_yaw_20260901/plans/path_meanflow"
    old = root / "simulation/ros_ws/runtime/preliminary_map_my_yaw_setup_v2_20260901/executions/path_meanflow"
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for task_id, ax in enumerate(axes):
        plan = json.loads((plans / f"task_{task_id:03d}.json").read_text())
        path = np.asarray(plan["path"])
        historic = json.loads((old / f"task_{task_id:03d}.json").read_text())
        ax.plot(path[:, 0], path[:, 1], "k-", lw=2, label="Original MPT reference")
        ax.plot([s["x"] for s in historic["samples"]], [s["y"] for s in historic["samples"]], color="#d95f02", alpha=.5, lw=1, linestyle="--", label="Historical CAP (60 s budget)")
        for index, row in enumerate(replay_groups[task_id]):
            if "samples" not in row:
                continue
            ax.plot([s["x"] for s in row["samples"]], [s["y"] for s in row["samples"]], lw=1.1, alpha=.85, label=f"Slow tracker r{index + 1}: {row['status']}")
        goal = plan["goal"]
        ax.scatter(*plan["start"][:2], marker="o", color="black", s=25)
        ax.scatter(*goal[:2], marker="*", color="black", s=90)
        ax.arrow(goal[0], goal[1], .5 * np.cos(goal[2]), .5 * np.sin(goal[2]), width=.015, color="black")
        ax.set_title(f"Frozen task {task_id}")
        ax.set_xlabel("world x (m)")
        ax.set_ylabel("world y (m)")
        ax.axis("equal")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    figure.suptitle("Saved path replay diagnostic; different controllers and time budgets, not a method ranking", fontsize=10)
    figure.tight_layout()
    figure.savefig(directory / "reference_replay.png", dpi=150)
    plt.close(figure)
    print(json.dumps({"experts": result["training_expert_plane_stability"], "replay": replay_summary}, indent=2))


if __name__ == "__main__":
    main()
