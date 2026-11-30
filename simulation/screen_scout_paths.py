"""Bounded offline Scout silhouette screening of existing, unchanged paths.

Checks actual subcell XY and yaw, not rounded yaw-label lookups. Raster overlap
is a conservative XY proxy, not measured 3D collision. Original assets are read
only. Missing obstacle maps are explicitly unassessed, never counted as free.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from geometry.scout import SCOUT_GEOMETRY, footprint_grid_cells


def densify_poses(path, spacing_m=.025, yaw_step_rad=np.pi / 180):
    path = np.asarray(path, dtype=float)
    if path.shape[1] == 2:
        delta = np.gradient(path, axis=0)
        path = np.column_stack([path, np.arctan2(delta[:, 1], delta[:, 0])])
    path = path.copy()
    path[:, 2] = np.unwrap(path[:, 2])
    result = []
    for a, b in zip(path[:-1], path[1:]):
        steps = max(1, int(np.ceil(np.linalg.norm(b[:2]-a[:2]) / spacing_m)),
                    int(np.ceil(abs(b[2]-a[2]) / yaw_step_rad)))
        result.append(a + np.arange(steps)[:, None] / steps * (b-a))
    return np.concatenate(result + [path[-1:]])


def audit_path(path, obstacle_mask, unknown_mask, origin_xy, resolution):
    poses = densify_poses(path)
    shape = unknown_mask.shape
    rows, cols, hit, inside = footprint_grid_cells(poses, shape, origin_xy, resolution)
    rr, cc = np.clip(rows, 0, shape[0]-1), np.clip(cols, 0, shape[1]-1)
    outside = (hit & ~inside).any(1)
    unknown = (hit & inside & unknown_mask[rr, cc]).any(1)
    obstacle = None if obstacle_mask is None else (hit & inside & obstacle_mask[rr, cc]).any(1)
    padded = footprint_grid_cells(poses, shape, origin_xy, resolution, padding_m=.15)
    pr, pc, ph, pi = padded
    padded_outside = (ph & ~pi).any(1)
    if obstacle_mask is not None:
        pr, pc = np.clip(pr, 0, shape[0]-1), np.clip(pc, 0, shape[1]-1)
        buffer_obstacle = (ph & pi & obstacle_mask[pr, pc]).any(1)
        body_clear = bool(not (obstacle | unknown | outside).any())
    else:
        buffer_obstacle, body_clear = None, None
    record = {
        "sampled_poses": len(poses), "obstacle_data_available": obstacle_mask is not None,
        "body_clear_under_xy_proxy": body_clear,
        "outside_known_grid": bool(outside.any()), "unknown_cell_overlap": bool(unknown.any()),
        "obstacle_overlap": None if obstacle is None else bool(obstacle.any()),
        "poses_outside_known_grid": int(outside.sum()),
        "poses_overlapping_unknown": int(unknown.sum()),
        "poses_overlapping_obstacles": None if obstacle is None else int(obstacle.sum()),
        "body_clear_but_box_buffer_obstacle_flag": None if obstacle is None else bool(body_clear and buffer_obstacle.any()),
        "box_buffer_outside_known_grid": bool(padded_outside.any()),
    }
    for name, index in (("start", 0), ("goal", -1)):
        record[name] = {"outside_known_grid": bool(outside[index]),
                        "unknown_cell_overlap": bool(unknown[index]),
                        "obstacle_overlap": None if obstacle is None else bool(obstacle[index])}
    flags = outside | unknown | (obstacle if obstacle is not None else False)
    first = np.flatnonzero(flags)
    record["first_flagged_pose"] = poses[first[0]].tolist() if len(first) else None
    return record


def load_binary_pcd_xyz(path):
    """Read the float32 binary PCD format used by the recorded canonical map."""
    with Path(path).open("rb") as handle:
        header = {}
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"No DATA header: {path}")
            words = line.decode("ascii").split()
            if not words or words[0].startswith("#"):
                continue
            header[words[0]] = words[1:]
            if words[0] == "DATA":
                break
        fields = header["FIELDS"]
        if (header["DATA"] != ["binary"] or set(header["TYPE"]) != {"F"}
                or set(header["SIZE"]) != {"4"} or set(header["COUNT"]) != {"1"}):
            raise ValueError(f"Not the recorded float32 binary PCD format: {path}")
        count = int(header["POINTS"][0])
        values = np.fromfile(handle, dtype="<f4", count=count*len(fields)).reshape(count, len(fields))
    return values[:, [fields.index(k) for k in ("x", "y", "z")]]


def recover_recorded_forest_mask(map_data, canonical_base):
    """Reproduce the stored >2 m endpoint-mask proxy, not a new Scout mask."""
    with np.load(canonical_base.with_suffix(".npz")) as original:
        if not np.array_equal(original["elevation"], map_data["tensor"][..., 0]):
            raise ValueError("Canonical forest sidecar no longer matches saved training elevation")
        for i, key, sign in ((1, "normal_x", -1), (2, "normal_y", -1), (3, "normal_z", 1)):
            if not np.array_equal(sign*original[key], map_data["tensor"][..., i]):
                raise ValueError(f"Canonical forest normal export no longer matches: {key}")
    points = load_binary_pcd_xyz(canonical_base.with_suffix(".pcd"))
    resolution = float(map_data["resolution"])
    bounds = map_data["bounds"]
    elevation = map_data["tensor"][..., 0]
    col = (points[:, 0]-bounds[0]) / resolution - .5
    row = (points[:, 1]-bounds[2]) / resolution - .5
    inside = (np.isfinite(points).all(1) & (col >= 0) & (col <= elevation.shape[1]-1)
              & (row >= 0) & (row <= elevation.shape[0]-1))
    fitted = np.full(len(points), np.nan)
    fitted[inside] = map_coordinates(elevation.astype(float), [row[inside], col[inside]],
                                     order=1, mode="nearest")
    stored = map_data["endpoint_obstacle_filter"]
    above = np.isfinite(fitted) & (points[:, 2]-fitted > stored["height_threshold_m"])
    mask = np.zeros(elevation.shape, dtype=bool)
    cc = np.floor((points[above, 0]-bounds[0])/resolution).astype(int)
    rr = np.floor((points[above, 1]-bounds[2])/resolution).astype(int)
    inside = (rr >= 0) & (rr < mask.shape[0]) & (cc >= 0) & (cc < mask.shape[1])
    mask[rr[inside], cc[inside]] = True
    stats = {"point_count": len(points), "above_surface_point_count": int(above.sum()),
             "occupied_cell_count": int(mask.sum())}
    for key, value in stats.items():
        if value != stored[key]:
            raise ValueError(f"Recovered forest mask differs from saved generation record: {key}: {value} != {stored[key]}")
    return mask, {**stats, "height_threshold_m": stored["height_threshold_m"],
                  "source": str(canonical_base.with_suffix(".pcd")),
                  "interpretation": "Recorded above-surface endpoint proxy; not height-resolved Scout collision"}


def summarize(rows):
    assessed = [r for r in rows if r["obstacle_data_available"]]
    return {
        "paths": len(rows), "obstacle_assessed": len(assessed),
        "unassessed_missing_obstacles": len(rows)-len(assessed),
        "body_clear_under_xy_proxy": sum(r["body_clear_under_xy_proxy"] for r in assessed),
        "obstacle_overlap": sum(r["obstacle_overlap"] for r in assessed),
        "outside_known_grid": sum(r["outside_known_grid"] for r in rows),
        "unknown_cell_overlap": sum(r["unknown_cell_overlap"] for r in rows),
        "body_clear_but_box_buffer_obstacle_flag": sum(r["body_clear_but_box_buffer_obstacle_flag"] for r in assessed),
        "endpoint_obstacle_overlap": sum(any(r[k]["obstacle_overlap"] for k in ("start", "goal")) for r in assessed),
        "endpoint_outside_known_grid": sum(any(r[k]["outside_known_grid"] for k in ("start", "goal")) for r in rows),
    }


def plot_examples(groups, forest_data, forest_obstacle, grid_file, destination):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.transforms import Affine2D

    with np.load(grid_file) as grid:
        resolution = float(np.median(np.diff(grid["x"])))
        origin = (float(grid["x"][0])-resolution/2, float(grid["y"][0])-resolution/2)
        live_mask = np.asarray(grid["obstacle_mask"]) > .5
    live_row = next(r for r in groups["saved_MPT_map_my"] if r["task_id"] == 4)
    forest_row = next(r for r in groups["forest_env000001"] if r["outside_known_grid"])
    examples = [
        ("Saved MPT task 4: endpoint XY overlap", live_mask, origin, resolution, live_row["first_flagged_pose"]),
        ("Training forest path 44: leaves known crop", forest_obstacle,
         (forest_data["bounds"][0], forest_data["bounds"][2]), float(forest_data["resolution"]), forest_row["first_flagged_pose"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (title, obstacle, origin, resolution, pose) in zip(axes, examples):
        x, y, yaw = pose
        extent = (origin[0], origin[0]+obstacle.shape[1]*resolution,
                  origin[1], origin[1]+obstacle.shape[0]*resolution)
        ax.set_facecolor("#dddddd")
        ax.imshow(obstacle, origin="lower", extent=extent, cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
        transform = Affine2D().rotate(yaw).translate(x, y)+ax.transData
        for i, (xmin, xmax, ymin, ymax) in enumerate(SCOUT_GEOMETRY.footprint_rectangles_m):
            ax.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, transform=transform,
                                  edgecolor="#155f96", facecolor="#3a9bdd", alpha=.35,
                                  label="Scout collision silhouette" if i == 0 else None))
        ax.add_patch(Circle((x, y), .2, fill=False, linestyle="--", edgecolor="black", label="Old r=0.2 m circle"))
        ax.plot(x, y, "k.")
        ax.arrow(x, y, .6*np.cos(yaw), .6*np.sin(yaw), width=.01, color="#155f96")
        ax.set(xlim=(x-1.2, x+1.2), ylim=(y-1.2, y+1.2), xlabel="world/crop x (m)", ylabel="world/crop y (m)", title=title)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Conservative XY proxy only; gray = outside known crop, red = obstacle raster", fontsize=10)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    method = json.loads((root/"data/path_meanflow_uav_canonical_mgda_sgd/stage1_method.json").read_text())
    names = [next(n for n in method["train_environments"] if n.startswith(g))
             for g in ("dataset1_", "desert_", "forest_")]
    groups = {}
    sources = {}
    for name in names:
        directory = root/"data/stage1_combined/train"/name
        with (directory/"map.p").open("rb") as handle:
            data = pickle.load(handle)
        shape = data["tensor"].shape[:2]
        unknown = ~np.asarray(data.get("valid_mask", np.ones(shape)), dtype=bool)
        unknown |= ~np.isfinite(data["tensor"]).all(-1)
        obstacle = None
        if name == "forest_env000001":
            canonical = Path("/home/sdu/uneven_planner/dataset/canonical/forest/reviewed_regions/train/map_001")
            obstacle, sources[name] = recover_recorded_forest_mask(data, canonical)
            forest_data, forest_obstacle = data, obstacle
        else:
            sources[name] = {"obstacle_source": None,
                             "interpretation": "No obstacle raster stored in this training map; crop/unknown coverage only"}
        rows = []
        for file in sorted(directory.glob("path_*.p")):
            with file.open("rb") as handle:
                path = pickle.load(handle)["path"]
            result = audit_path(path, obstacle, unknown, (data["bounds"][0], data["bounds"][2]), float(data["resolution"]))
            rows.append({"path_file": file.name, **result})
        groups[name] = rows
        print(json.dumps({"group": name, **summarize(rows)}), flush=True)
    with np.load(root/"simulation/ros_ws/runtime/map_my_full_grid.npz") as grid:
        unknown = ~np.isfinite(grid["elevation"])
        normals = np.stack([grid[k] for k in ("normal_x", "normal_y", "normal_z")], -1)
        unknown |= ~np.isfinite(normals).all(-1) | (np.linalg.norm(normals, axis=-1) < 1e-9)
        obstacle = grid["obstacle_mask"] > .5
        resolution = float(np.median(np.diff(grid["x"])))
        origin = (float(grid["x"][0])-resolution/2, float(grid["y"][0])-resolution/2)
    plans = root/"simulation/ros_ws/runtime/preliminary_map_my_yaw_20260901/plans/path_meanflow"
    rows = []
    for file in sorted(plans.glob("task_*.json")):
        plan = json.loads(file.read_text())
        if plan["found"]:
            rows.append({"task_id": plan["task_id"], **audit_path(plan["path"], obstacle, unknown, origin, resolution)})
    groups["saved_MPT_map_my"] = rows
    sources["saved_MPT_map_my"] = {"source": "simulation/ros_ws/runtime/map_my_full_grid.npz",
                                   "interpretation": "Legacy Gazebo grid obstacle/unknown cells; XY overlap is not measured 3D collision"}
    result = {
        "evidence_label": "bounded_scout_path_xy_proxy_screen_not_formal_method_evaluation",
        "original_paths_labels_weights_modified": False, "training_or_simulator_started": False,
        "geometry": SCOUT_GEOMETRY.to_dict(),
        "sampling": {"max_translation_m": .025, "max_yaw_step_deg": 1,
                     "pose_quantization": "none; exact XY and yaw at each sampled pose",
                     "continuous_sweep_certified": False},
        "buffer_probe": {"rectangle_axis_padding_m": .15,
                         "interpretation": "Conservative diagnostic box buffer only, not a new required safety margin or Euclidean clearance"},
        "sources": sources, "summary": {name: summarize(rows) for name, rows in groups.items()},
        "paths": groups,
        "limitations": ["Missing training obstacle maps are not assumed obstacle-free.",
                        "Forest recorded >2 m endpoint proxy is not the same obstacle definition as live Gazebo.",
                        "XY overlap, crop/unknown coverage, and box-buffer warnings are distinct, potentially overlapping flags.",
                        "No real 3D collisions, dynamic stability, analytic-spline gates, or navigation success are measured.",
                        "No original paths are dropped based on this diagnostic."]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"path_screen.json").write_text(json.dumps(result, indent=2)+"\n")
    plot_examples(groups, forest_data, forest_obstacle,
                  root/"simulation/ros_ws/runtime/map_my_full_grid.npz", args.output_dir/"footprint_examples.png")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
