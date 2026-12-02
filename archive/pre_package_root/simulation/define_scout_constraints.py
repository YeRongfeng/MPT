"""Verify Scout geometry and produce separate, bounded diagnostic label samples.

No training, model inference, protected final test, original-data overwrite, or
change to historical training/cache semantics. Run from the repository root.
"""

import argparse
import json
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from dataLoader_dit import STABILITY_MAP_SEMANTIC_VERSION, compute_map_yaw_bins
from geometry.scout import (
    SCOUT_GEOMETRY,
    SCOUT_FOOTPRINT_SEMANTICS,
    SCOUT_SUPPORT_SEMANTICS,
    SCOUT_TRAINING_NORMAL_SEMANTICS,
    decode_saved_training_normals,
    footprint_yaw_map,
    orient_normals_upward,
    stability_yaw_map,
    support_margin,
)
from simulation.scout_physics_audit import scout_geometry


def verify_urdf(urdf):
    """Reject parameter drift before writing labels for this specific Scout."""
    measured = scout_geometry(urdf)
    configured = SCOUT_GEOMETRY.to_dict()
    for key in ("mass_kg", "com_base_xyz_m", "com_height_flat_ground_m",
                "contact_center_half_x_m", "contact_center_half_y_m", "wheel_radius_m"):
        if not np.allclose(measured[key], configured[key], atol=1e-10, rtol=0):
            raise ValueError(f"Scout geometry drift: {key}: URDF={measured[key]}, config={configured[key]}")
    robot = ET.parse(urdf).getroot()
    boxes = robot.findall("link[@name='base_link']/collision/geometry/box")
    actual = [np.fromstring(box.get("size"), sep=" ")[:2] for box in boxes]
    g = SCOUT_GEOMETRY
    expected = [[g.chassis_length_m, g.chassis_width_m],
                [g.crossbar_length_m, g.crossbar_width_m]]
    if len(actual) != 2 or not np.allclose(actual, expected, atol=1e-10, rtol=0):
        raise ValueError(f"Scout chassis footprint drift: {actual}")
    for collision in robot.findall("link[@name='base_link']/collision"):
        xyz = np.fromstring(collision.find("origin").get("xyz"), sep=" ")
        rpy = np.fromstring(collision.find("origin").get("rpy"), sep=" ")
        if not np.allclose(xyz[:2], 0) or not np.allclose(rpy, 0):
            raise ValueError("Scout chassis collision origins no longer match the XY rectangles")
    for location in ("front_left", "front_right", "rear_left", "rear_right"):
        cylinder = robot.find(f"link[@name='{location}_wheel_link']/collision/geometry/cylinder")
        if not np.allclose([float(cylinder.get("radius")), float(cylinder.get("length"))],
                           [g.wheel_radius_m, g.wheel_width_m], atol=1e-10, rtol=0):
            raise ValueError(f"Scout wheel footprint drift: {location}")
    return measured


def path_support(path, normals, bounds):
    """Dense <=5 cm segment audit; flip per-cell normals before interpolation."""
    path = np.asarray(path, dtype=float)
    if path.shape[1] == 2:
        delta = np.gradient(path, axis=0)
        path = np.column_stack([path, np.arctan2(delta[:, 1], delta[:, 0])])
    yaw = np.unwrap(path[:, 2])
    dense = []
    for i, distance in enumerate(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)):
        fractions = np.arange(max(1, int(np.ceil(distance / .05))))
        fractions = fractions / len(fractions)
        dense.append(np.column_stack([
            path[i, :2] + fractions[:, None] * (path[i + 1, :2] - path[i, :2]),
            yaw[i] + fractions * (yaw[i + 1] - yaw[i]),
        ]))
    dense = np.concatenate(dense + [path[-1:]])
    normals = orient_normals_upward(normals)
    h, w = normals.shape[:2]
    col = (dense[:, 0] - bounds[0]) / ((bounds[1] - bounds[0]) / w) - .5
    row = (dense[:, 1] - bounds[2]) / ((bounds[3] - bounds[2]) / h) - .5
    sampled = np.stack([map_coordinates(normals[..., k], [row, col], order=1, mode="nearest")
                        for k in range(3)], -1)
    inside = ((dense[:, 0] >= bounds[0]) & (dense[:, 0] < bounds[1])
              & (dense[:, 1] >= bounds[2]) & (dense[:, 1] < bounds[3]))
    margin = support_margin(sampled, dense[:, 2])
    return {"passed": bool(inside.all() and (margin > 0).all()),
            "minimum_margin_m": float(margin.min())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True, help="Freshly expanded original Scout URDF")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid-cache", type=Path, default=Path("simulation/ros_ws/runtime/map_my_full_grid.npz"))
    args = parser.parse_args()
    measured = verify_urdf(args.urdf)
    root = Path(__file__).resolve().parents[1]
    method = json.loads((root / "data/path_meanflow_uav_canonical_mgda_sgd/stage1_method.json").read_text())
    # Fixed selection from declared training environments; no validation/final.
    names = [next(n for n in method["train_environments"] if n.startswith(group))
             for group in ("dataset1_", "desert_", "forest_")]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "scout_vehicle.json").write_text(json.dumps({
        "source_urdf": str(args.urdf.resolve()), "verified_urdf_geometry": measured,
        "geometry": SCOUT_GEOMETRY.to_dict(), "units": "meters, kilograms, radians",
        "support_semantics": SCOUT_SUPPORT_SEMANTICS,
        "footprint_semantics": SCOUT_FOOTPRINT_SEMANTICS,
        "training_normal_decode": SCOUT_TRAINING_NORMAL_SEMANTICS,
        "excluded_from_geometric_parameters": ["effective_drive_gain", "speed_envelope", "curvature_limit", "safety_clearance", "goal_tolerances"],
    }, indent=2) + "\n")
    comparison = []
    yaw_bins = 36
    for name in names:
        folder = root / "data/stage1_combined/train" / name
        with (folder / "map.p").open("rb") as handle:
            terrain = pickle.load(handle)
        stored_normals = np.asarray(terrain["tensor"])[..., 1:4]
        normals = decode_saved_training_normals(stored_normals)
        margin = stability_yaw_map(normals, yaw_bins)
        valid = np.isfinite(normals).all(-1) & (np.linalg.norm(normals, axis=-1) > 1e-9)
        valid &= np.asarray(terrain.get("valid_mask", np.ones(normals.shape[:2])), dtype=bool)
        margin = np.where(valid[..., None], margin, -np.inf)
        safe = margin > 0
        # New filename/directory, with the physical definition stored explicitly.
        np.savez_compressed(output / f"{name}_scout_support.npz",
                            support_margin_m=margin.astype(np.float32), yaw_stability=safe,
                            valid_mask=valid, yaw_bins=yaw_bins,
                            yaw_angles_rad=-np.pi + np.arange(yaw_bins) * 2 * np.pi / yaw_bins,
                            bounds=np.asarray(terrain["bounds"]), resolution=float(terrain["resolution"]),
                            semantic_version=np.asarray(SCOUT_SUPPORT_SEMANTICS),
                            normal_decode=np.asarray(SCOUT_TRAINING_NORMAL_SEMANTICS),
                            com_base_xyz_m=SCOUT_GEOMETRY.com_base_xyz_m,
                            com_height_m=SCOUT_GEOMETRY.com_height_flat_ground_m,
                            half_x_m=SCOUT_GEOMETRY.contact_center_half_x_m,
                            half_y_m=SCOUT_GEOMETRY.contact_center_half_y_m)
        # Stage 1 environments need not have a Stage 2 cache. Recompute the
        # unchanged historical label function in memory for all three samples.
        old = compute_map_yaw_bins(stored_normals[..., 0], stored_normals[..., 1], stored_normals[..., 2],
                                   yaw_bins=yaw_bins).cpu().numpy() > .5
        expert = []
        for file in sorted(folder.glob("path_*.p")):
            with file.open("rb") as handle:
                path = pickle.load(handle)["path"]
            expert.append(path_support(path, normals, terrain["bounds"]))
        selected = valid[..., None] & np.ones((1, 1, yaw_bins), dtype=bool)
        count = int(selected.sum())
        gy, gx = np.gradient(terrain["tensor"][..., 0], float(terrain["resolution"]))
        reference = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        reference /= np.linalg.norm(reference, axis=-1, keepdims=True)
        sloped = valid & (np.linalg.norm(reference[..., :2], axis=-1) > .1)
        def normal_alignment(values):
            values = orient_normals_upward(values)
            values = values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-9)
            return float(np.median((values*reference).sum(-1)[sloped]))
        comparison.append({
            "environment": name, "legacy_semantics": STABILITY_MAP_SEMANTIC_VERSION,
            "legacy_label_source": "unchanged_legacy_function_recomputed_in_memory",
            "valid_pose_labels": count,
            "legacy_safe_fraction": float(old[selected].mean()),
            "scout_safe_fraction": float(safe[selected].mean()),
            "changed_pose_labels": int(((old != safe) & selected).sum()),
            "old_safe_new_unsafe": int((old & ~safe & selected).sum()),
            "old_unsafe_new_safe": int((~old & safe & selected).sum()),
            "expert_paths": len(expert), "expert_support_passed": sum(r["passed"] for r in expert),
            "expert_minimum_margin_m": min(r["minimum_margin_m"] for r in expert),
            "normal_encoding_check": {
                "sloped_pixels": int(sloped.sum()),
                "reference": "upward_normal_from_saved_elevation_gradient; horizontal_norm>0.1",
                "median_dot_stored_oriented_vs_reference": normal_alignment(stored_normals),
                "median_dot_decoded_vs_reference": normal_alignment(normals),
            },
        })
    with np.load(args.grid_cache) as grid:
        valid = np.isfinite(grid["elevation"]) & (grid["obstacle_mask"] < .5)
        normals = np.stack([grid[k] for k in ("normal_x", "normal_y", "normal_z")], -1)
        valid &= np.isfinite(normals).all(-1) & (np.linalg.norm(normals, axis=-1) > 1e-9)
        resolution = float(np.median(np.diff(grid["x"])))
        free_yaw = footprint_yaw_map(valid, resolution, yaw_bins)
        np.savez_compressed(output / "map_my_scout_footprint.npz", free_yaw=free_yaw,
                            x=grid["x"], y=grid["y"], resolution=resolution, yaw_bins=yaw_bins,
                            yaw_angles_rad=-np.pi + np.arange(yaw_bins) * 2 * np.pi / yaw_bins,
                            semantic_version=np.asarray(SCOUT_FOOTPRINT_SEMANTICS),
                            footprint_rectangles_m=SCOUT_GEOMETRY.footprint_rectangles_m)
    result = {
        "evidence_label": "bounded_scout_parameter_label_diagnostic_not_training_or_method_comparison",
        "training_defaults_changed": False, "original_caches_or_paths_overwritten": False,
        "model_training_or_inference": False,
        "support_semantics": SCOUT_SUPPORT_SEMANTICS,
        "training_normal_decode": SCOUT_TRAINING_NORMAL_SEMANTICS,
        "training_environment_comparison": comparison,
        "simulation_footprint": {"grid_shape": list(valid.shape), "resolution_m": resolution,
                                 "center_free_fraction": float(valid.mean()),
                                 "body_free_pose_fraction": float(free_yaw.mean()),
                                 "semantics": SCOUT_FOOTPRINT_SEMANTICS},
        "limitations": ["Support is quasi-static/local-plane only, not dynamic traction safety.",
                        "XY raster footprint ignores obstacle height and underbody clearance.",
                        "Support margin in meters is not the old XY-yaw ESDF or its safety threshold.",
                        "Historical model inputs, labels, caches, weights and default 0.2 m circle remain unchanged; new Scout integration is separate.",
                        "Curvature/speed/drive response and safety margins are not determined by URDF geometry alone."],
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
