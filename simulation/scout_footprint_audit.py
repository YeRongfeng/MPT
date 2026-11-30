"""Check saved MPT references against a conservative Scout XY silhouette."""

import argparse
import json
from pathlib import Path

import numpy as np

from geometry.scout import footprint_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    grid = np.load(root / "simulation/ros_ws/runtime/map_my_full_grid.npz")
    valid = np.isfinite(grid["elevation"]) & (grid["obstacle_mask"] < .5)
    for channel in ("normal_x", "normal_y", "normal_z"):
        valid &= np.isfinite(grid[channel])
    xs, ys = grid["x"], grid["y"]
    resolution = float(np.median(np.diff(xs)))
    footprint = footprint_points()
    rows = []
    for file in sorted((root / "simulation/ros_ws/runtime/preliminary_map_my_yaw_20260901/plans/path_meanflow").glob("task_*.json")):
        payload = json.loads(file.read_text())
        path = np.asarray(payload["path"], float)
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
        dense_s = np.linspace(0, distance[-1], int(np.ceil(distance[-1] / .05)) + 1)
        dense = np.column_stack([np.interp(dense_s, distance, path[:, 0]),
                                 np.interp(dense_s, distance, path[:, 1]),
                                 np.interp(dense_s, distance, np.unwrap(path[:, 2]))])
        cos, sin = np.cos(dense[:, 2:3]), np.sin(dense[:, 2:3])
        x = dense[:, 0:1] + cos * footprint[:, 0] - sin * footprint[:, 1]
        y = dense[:, 1:2] + sin * footprint[:, 0] + cos * footprint[:, 1]
        cols = np.rint((x - xs[0]) / resolution).astype(int)
        rr = np.rint((y - ys[0]) / resolution).astype(int)
        inside = (cols >= 0) & (cols < len(xs)) & (rr >= 0) & (rr < len(ys))
        known_free = np.zeros(inside.shape, bool)
        known_free[inside] = valid[rr[inside], cols[inside]]
        rows.append({"task_id": payload["task_id"], "conservative_footprint_clear": bool(known_free.all()),
                     "reference_pose_count": len(dense), "poses_with_nonfree_footprint": int((~known_free.all(1)).sum()),
                     "unknown_outside_grid_samples": int((~inside).sum())})
    result = {"evidence_label": "saved_MPT_conservative_XY_footprint_diagnostic",
              "interpretation": "Flat XY silhouettes projected on a binary obstacle grid; flag means possible clearance conflict, not measured Gazebo collision. Terrain-obstacle height and 3D chassis clearance are not resolved.",
              "footprint_points": len(footprint), "count": len(rows),
              "clear_count": sum(row["conservative_footprint_clear"] for row in rows), "tasks": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
