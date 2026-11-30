"""Audit saved training/reference paths against Scout quasi-static geometry."""

import argparse
import json
import math
import pickle
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from simulation.live_planning import load_live_crop


def scout_geometry(urdf):
    robot = ET.parse(urdf).getroot()
    transforms = {"base_link": np.eye(4)}
    joints = robot.findall("joint")
    for _ in joints:
        for joint in joints:
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            if parent not in transforms or child in transforms:
                continue
            origin = joint.find("origin")
            attrib = {} if origin is None else origin.attrib
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(attrib.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(attrib.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            transforms[child] = transforms[parent] @ transform
    moment = np.zeros(3)
    mass = 0.0
    for link in robot.findall("link"):
        inertia = link.find("inertial")
        if inertia is None:
            continue
        weight = float(inertia.find("mass").get("value"))
        origin = inertia.find("origin")
        xyz = np.zeros(3) if origin is None else np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        moment += weight * (transforms[link.get("name")] @ np.r_[xyz, 1])[:3]
        mass += weight
    com = moment / mass
    wheel_names = [f"{location}_wheel_link" for location in (
        "front_left", "front_right", "rear_left", "rear_right"
    )]
    centers = np.array([transforms[name][:3, 3] for name in wheel_names])
    wheel_radius = float(robot.find("link[@name='front_left_wheel_link']/collision/geometry/cylinder").get("radius"))
    ground_z = float(centers[:, 2].mean() - wheel_radius)
    return {
        "mass_kg": mass, "com_base_xyz_m": com.tolist(),
        "com_height_flat_ground_m": float(com[2] - ground_z),
        "contact_center_half_x_m": float(np.max(np.abs(centers[:, 0]))),
        "contact_center_half_y_m": float(np.max(np.abs(centers[:, 1]))),
        "wheel_radius_m": wheel_radius, "base_height_on_flat_ground_m": -ground_z,
    }


def plane_margin(normals, yaw, geometry):
    """COM gravity projection inside a rectangle at wheel contact centers.

    Local terrain is a plane; contacts form a rectangle. This ignores slip,
    acceleration, suspension, rough contact, and finite wheel-patch width.
    """
    normals = np.asarray(normals, dtype=float)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    normals = normals * np.where(normals[..., 2:3] < 0, -1, 1)
    heading = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], -1)
    forward = heading - (heading * normals).sum(-1, keepdims=True) * normals
    forward /= np.maximum(np.linalg.norm(forward, axis=-1, keepdims=True), 1e-9)
    left = np.cross(normals, forward)
    h = geometry["com_height_flat_ground_m"]
    com = geometry["com_base_xyz_m"]
    nz = np.maximum(normals[..., 2], 1e-9)
    gx = com[0] - h * forward[..., 2] / nz
    gy = com[1] - h * left[..., 2] / nz
    return np.minimum(geometry["contact_center_half_x_m"] - np.abs(gx),
                      geometry["contact_center_half_y_m"] - np.abs(gy))


def path_margin(path, normal_map, geometry, bounds=(-10, 10, -10, 10)):
    path = np.asarray(path, dtype=float)
    xy = path[:, :2]
    normal_map = np.asarray(normal_map, dtype=float)
    # Orient each cell before interpolation: opposite PCL signs otherwise
    # cancel at cell boundaries and manufacture a near-vertical surface.
    normal_map = normal_map * np.where(normal_map[..., 2:3] < 0, -1, 1)
    if path.shape[1] == 2:
        tangent = np.gradient(xy, axis=0)
        path = np.column_stack([xy, np.arctan2(tangent[:, 1], tangent[:, 0])])
    # Include segment interiors at <=0.05 m to find narrow unsafe patches.
    pieces = []
    yaw = np.unwrap(path[:, 2])
    for index, distance in enumerate(np.linalg.norm(np.diff(xy, axis=0), axis=1)):
        fractions = np.arange(max(1, int(math.ceil(distance / 0.05))))
        fractions = fractions / len(fractions)
        pieces.append(np.column_stack([
            xy[index] + fractions[:, None] * (xy[index + 1] - xy[index]),
            yaw[index] + fractions * (yaw[index + 1] - yaw[index]),
        ]))
    dense = np.concatenate(pieces + [path[-1:]])
    height, width = normal_map.shape[:2]
    x = (dense[:, 0] - bounds[0]) / ((bounds[1] - bounds[0]) / width) - 0.5
    y = (dense[:, 1] - bounds[2]) / ((bounds[3] - bounds[2]) / height) - 0.5
    normals = np.stack([map_coordinates(normal_map[..., channel], [y, x], order=1, mode="nearest") for channel in range(3)], -1)
    inside = ((dense[:, 0] >= bounds[0]) & (dense[:, 0] < bounds[1]) &
              (dense[:, 1] >= bounds[2]) & (dense[:, 1] < bounds[3]))
    margins = plane_margin(normals, dense[:, 2], geometry)
    return {
        "plane_stability_pass": bool(np.isfinite(margins).all() and (margins > 0).all() and inside.all()),
        "minimum_plane_margin_m": float(margins.min()),
        "out_of_bounds": bool(not inside.all()),
        "sample_count": len(dense),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    geometry = scout_geometry(args.urdf)
    method = json.loads((root / "data/path_meanflow_uav_canonical_mgda_sgd/stage1_method.json").read_text())
    groups = defaultdict(list)
    failures = []
    for name in method["train_environments"]:
        directory = root / "data/stage1_combined/train" / name
        with (directory / "map.p").open("rb") as handle:
            terrain = pickle.load(handle)
        normals = np.asarray(terrain["tensor"])[..., 1:4]
        for file in sorted(directory.glob("path_*.p")):
            with file.open("rb") as handle:
                path = pickle.load(handle)["path"]
            metric = path_margin(path, normals, geometry)
            groups[name.split("_env")[0]].append(metric)
            if not metric["plane_stability_pass"]:
                failures.append({"environment": name, "path": file.name, **metric})
        if sum(len(values) for values in groups.values()) % 2000 == 0:
            print(json.dumps({"expert_paths_checked": sum(len(values) for values in groups.values())}), flush=True)
    summary = {}
    for group, rows in groups.items():
        summary[group] = {"count": len(rows), "plane_stability_pass": sum(row["plane_stability_pass"] for row in rows),
                          "minimum_margin_m": min(row["minimum_plane_margin_m"] for row in rows),
                          "margin_p05_p50_m": np.quantile([row["minimum_plane_margin_m"] for row in rows], [.05, .5]).tolist()}
    manifest = json.loads((root / "simulation/ros_ws/runtime/preliminary_map_my_yaw_setup_v2_20260901/manifest.json").read_text())
    normals = load_live_crop(Path(manifest["grid_cache"]))["normals"]
    live = {}
    for method_name in manifest["methods"]:
        live[method_name] = []
        for task in manifest["tasks"]:
            file = root / "simulation/ros_ws/runtime/preliminary_map_my_yaw_20260901/plans" / method_name / f"task_{task['task_id']:03d}.json"
            plan = json.loads(file.read_text())
            if plan["found"]:
                live[method_name].append({"task_id": task["task_id"], **path_margin(plan["path"], normals, geometry)})
    result = {"evidence_label": "scout_plane_proxy_training_data_diagnostic_not_dynamic_safety",
              "geometry": geometry, "expert_summary": summary, "expert_failures": failures, "saved_references": live,
              "assumptions": "Local plane, four contact centers, vertical gravity, quasi-static; no dynamics or rough-contact certification."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"expert_summary": summary, "saved_references": {m: {"count": len(v), "pass": sum(r['plane_stability_pass'] for r in v)} for m, v in live.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
