"""Generate one path from a saved measured GridMap without ROS or a dataset."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from path_meanflow.inference.planner import PathMeanFlowPlanner
from deployment.maps import TerrainMap
from path_meanflow.config import DEFAULT_SOURCE_SEED
from path_meanflow.config import SAFETY_COST_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--map", required=True, help="NPZ containing measured GridMap layers and x/y cell centers")
    parser.add_argument("--start", type=float, nargs=3, required=True, metavar=("X", "Y", "YAW"))
    parser.add_argument("--goal", type=float, nargs=3, required=True, metavar=("X", "Y", "YAW"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-candidates", type=int, default=1,
                        help="1 for bare inference, 16 for the zero-privilege Visible-Observation Gate")
    parser.add_argument("--curvature-limit", type=float, default=SAFETY_COST_CONFIG.curvature_limit,
                        help="Visible gate peak curvature limit in inverse metres (default: 1.6)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SOURCE_SEED)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    planner = PathMeanFlowPlanner(args.checkpoint, args.device)
    terrain = TerrainMap.from_npz(args.map)
    start, goal = np.asarray(args.start), np.asarray(args.goal)
    center = (start[:2] + goal[:2]) / 2
    started = time.perf_counter()
    radius = planner.checkpoint.get("safety_cost_config", {}).get("vehicle_radius_meters", SAFETY_COST_CONFIG.vehicle_radius_meters)
    normals, mask = terrain.crop(center, vehicle_radius_meters=radius)
    prepared = time.perf_counter()
    local_start, local_goal = start.copy(), goal.copy()
    local_start[:2] -= center
    local_goal[:2] -= center
    gated = args.num_candidates > 1
    prediction = planner.plan(normals, mask, local_start, local_goal, seed=args.seed,
                              num_candidates=args.num_candidates, curvature_limit=args.curvature_limit,
                              return_diagnostics=gated)
    path, curvature = prediction[:2]
    path[:, :2] += center
    result = {
        "frame_id": terrain.frame_id,
        "path": path.tolist(),
        "curvature": curvature.tolist(),
        "start": start.tolist(), "goal": goal.tolist(),
        "crop_center_xy": center.tolist(),
        "map_preparation_time_s": prepared - started,
        "generation_time_s": time.perf_counter() - prepared,
        "seed": args.seed,
        "physical_validation": "not_performed",
    }
    if gated:
        result["physical_validation"] = "visible_observation_gate_only"
        result["visible_gate"] = prediction[2]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("path", "curvature")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
