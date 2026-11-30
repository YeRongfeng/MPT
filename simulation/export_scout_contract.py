"""Snapshot the actual Scout URDF/SDF geometry for dataset regeneration.

Offline only: no Gazebo server, data generation, model inference or training.
Contact values are resolved from emitted SDF and the installed SDF schema;
they are not measured traction coefficients or calibrated motion limits.
"""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from geometry.scout import SCOUT_GEOMETRY, SCOUT_SUPPORT_SEMANTICS
from simulation.define_scout_constraints import verify_urdf


def origin_transform(origin):
    attributes = {} if origin is None else origin.attrib
    result = np.eye(4)
    result[:3, 3] = np.fromstring(attributes.get("xyz", "0 0 0"), sep=" ")
    result[:3, :3] = Rotation.from_euler("xyz", np.fromstring(attributes.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return result


def collision_volumes(robot):
    """Primitive collisions in base_link at zero wheel angle, with exact AABBs."""
    transforms = {"base_link": np.eye(4)}
    joints = robot.findall("joint")
    for _ in joints:
        for joint in joints:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent in transforms and child not in transforms:
                transforms[child] = transforms[parent] @ origin_transform(joint.find("origin"))
    records = []
    for link in robot.findall("link"):
        for index, collision in enumerate(link.findall("collision")):
            pose = transforms[link.get("name")] @ origin_transform(collision.find("origin"))
            shape = next(iter(collision.find("geometry")))
            rotation = pose[:3, :3]
            if shape.tag == "box":
                dimensions = {"size_m": np.fromstring(shape.get("size"), sep=" ").tolist()}
                half_extent = np.abs(rotation) @ (np.asarray(dimensions["size_m"])/2)
                placeholder = False
            elif shape.tag == "cylinder":
                dimensions = {"radius_m": float(shape.get("radius")), "length_m": float(shape.get("length"))}
                axis = rotation[:, 2]
                half_extent = (dimensions["length_m"]/2*np.abs(axis)
                               + dimensions["radius_m"]*np.sqrt(np.maximum(0, 1-axis**2)))
                placeholder = False
            elif shape.tag == "sphere":
                dimensions = {"radius_m": float(shape.get("radius"))}
                half_extent = np.full(3, dimensions["radius_m"])
                placeholder = dimensions["radius_m"] == 0
            else:
                raise ValueError(f"Scout collision geometry changed: {link.get('name')}: {shape.tag}")
            records.append({"link": link.get("name"), "collision_index": index,
                            "type": shape.tag, **dimensions, "zero_volume_placeholder": placeholder,
                            "base_from_collision": pose.tolist(),
                            "aabb_base_min_m": (pose[:3, 3]-half_extent).tolist(),
                            "aabb_base_max_m": (pose[:3, 3]+half_extent).tolist()})
    return records


def contact_defaults(schema_dir):
    surface = ET.parse(schema_dir/"surface.sdf").getroot()
    collision = ET.parse(schema_dir/"collision.sdf").getroot()
    result = {}
    for name, section in (("mu", "friction"), ("mu2", "friction"),
                          ("kp", "contact"), ("kd", "contact"), ("min_depth", "contact")):
        value = surface.find(f"element[@name='{section}']/element[@name='ode']/element[@name='{name}']")
        result[name] = float(value.get("default"))
    result["max_contacts"] = int(collision.find("element[@name='max_contacts']").get("default"))
    return result


def resolve_contact(collision, defaults):
    result = {}
    for name, value in defaults.items():
        if name == "max_contacts":
            field = collision.find(name)
        else:
            section = "friction" if name in ("mu", "mu2") else "contact"
            field = collision.find(f"surface/{section}/ode/{name}")
        result[name] = {"value": value if field is None else float(field.text),
                        "source": "installed_sdf_schema_default" if field is None else "emitted_sdf_explicit"}
    return result


def source_friction_references(robot):
    links = {e.get("name") for e in robot.findall("link")}
    joints = {e.get("name") for e in robot.findall("joint")}
    return [{"reference": e.get("reference"),
             "reference_target_type": "link" if e.get("reference") in links else "joint" if e.get("reference") in joints else "unresolved",
             "mu1_written": float(e.findtext("mu1")), "mu2_written": float(e.findtext("mu2"))}
            for e in robot.findall("gazebo") if e.find("mu1") is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    measured = verify_urdf(args.urdf)
    robot = ET.parse(args.urdf).getroot()
    robot_text = subprocess.check_output(["gz", "sdf", "-p", str(args.urdf)], text=True, timeout=30)
    world_text = subprocess.check_output(["gz", "sdf", "-p", str(args.world)], text=True, timeout=30)
    emitted_robot, emitted_world = ET.fromstring(robot_text), ET.fromstring(world_text)
    schema_dir = Path("/usr/share/sdformat9")/emitted_robot.get("version")
    defaults = contact_defaults(schema_dir)
    contacts = [{"link": link.get("name"), "collision": collision.get("name"),
                 "sdf_schema_resolved": resolve_contact(collision, defaults)}
                for link in emitted_robot.findall("model/link") for collision in link.findall("collision")]
    world = emitted_world.find("world")
    terrain_contacts = [{"model": model.get("name"), "link": link.get("name"),
                         "collision": collision.get("name"),
                         "sdf_schema_resolved": resolve_contact(collision, defaults)}
                        for model in world.findall("model") for link in model.findall("link")
                        for collision in link.findall("collision")]
    source_world = ET.parse(args.world).getroot().find("world")
    misplaced = [{"model": model.get("name"), "link": link.get("name"),
                  "link_scoped_mu": link.findtext("surface/friction/ode/mu"),
                  "reason": "surface is under link, not under collision"}
                 for model in source_world.findall("model") for link in model.findall("link")
                 if link.find("surface") is not None]
    volumes = collision_volumes(robot)
    nonzero = [r for r in volumes if not r["zero_volume_placeholder"]]
    lower = np.min([r["aabb_base_min_m"] for r in nonzero], axis=0)
    upper = np.max([r["aabb_base_max_m"] for r in nonzero], axis=0)
    base_height = measured["base_height_on_flat_ground_m"]
    nonwheel = [r for r in nonzero if "wheel_link" not in r["link"]]
    drive = emitted_robot.find("model/plugin[@filename='libgazebo_ros_skid_steer_drive.so']")
    plugin_values = {name: float(drive.findtext(name)) for name in ("wheelSeparation", "wheelDiameter", "updateRate", "torque")}
    physics = world.find("physics")
    result = {
        "contract_id": "scout_simulator_regeneration_geometry_v1",
        "scope": "offline_launch_model_import_snapshot_not_dynamic_calibration",
        "sources": {"expanded_urdf": str(args.urdf.resolve()), "world": str(args.world.resolve()),
                    "sdf_version": emitted_robot.get("version"), "sdf_schema_directory": str(schema_dir)},
        "geometry_verified": measured, "planner_geometry": SCOUT_GEOMETRY.to_dict(),
        "collision_volumes_base_frame": volumes,
        "flat_ground_collision_envelope": {"minimum_xyz_m": (lower+[0, 0, base_height]).tolist(),
                                            "maximum_xyz_m": (upper+[0, 0, base_height]).tolist(),
                                            "overall_size_xyz_m": (upper-lower).tolist(),
                                            "lowest_nonwheel_collision_height_m": float(min(r["aabb_base_min_m"][2] for r in nonwheel)+base_height),
                                            "interpretation": "Geometry at zero wheel angle on a flat contact plane, not dynamic ground clearance"},
        "drive_plugin_config": {**plugin_values,
                                "interpretation": "wheelSeparation is plugin command mapping, not physical track or calibrated effective turn radius"},
        "physics": {"engine": physics.get("type"), "gravity_mps2": np.fromstring(world.findtext("gravity"), sep=" ").tolist(),
                    "max_step_size_s": float(physics.findtext("max_step_size")),
                    "real_time_update_rate_hz": float(physics.findtext("real_time_update_rate"))},
        "contact_import": {"robot_collisions": contacts, "terrain_collisions": terrain_contacts,
                           "urdf_friction_references": source_friction_references(robot),
                           "world_link_scoped_surfaces": misplaced,
                           "baseline_choice": "Preserve current emitted model; do not silently rewrite contact tags",
                           "limitations": "SDF/schema values are description defaults, not measured dynamic traction or proof that a runtime was not overridden"},
        "new_dataset_rules": {
            "units": "meters, kilograms, seconds, radians",
            "coordinates": "right-handed physical frame; x forward, y left, z up; raster rows +y, columns +x",
            "normal_storage": "physical unit normal, full-vector oriented upward; no nx/ny-only sign encoding",
            "model_and_sim_normal_convention": "same as new dataset; legacy decoder only when reading old maps",
            "support_semantics": SCOUT_SUPPORT_SEMANTICS,
            "support_hard_rule": "COM gravity projection strictly inside contact-center rectangle; static support only",
            "collision_rule": "Use full vehicle collision volumes and obstacle heights; 2D silhouette is only a conservative screening proxy",
            "collision_layers": "Persist ground, obstacle/height or source 3D cloud, observed and valid masks separately; never infer obstacle-free from finite normals",
            "endpoint_rule": "Check full-body coverage/collision and support at fixed start/goal yaw before path generation",
            "crop_rule": "Whole vehicle must be covered by known map, not just path center",
            "map_representation_proposal": {"extent_m": 20., "resolution_m": .2, "yaw_bins": 36,
                                            "status": "retained representation choices, not derived vehicle parameters"},
            "data_root_policy": "new independent dataset root and manifests; old data/checkpoints remain frozen",
        },
        "not_yet_confirmed_for_generation": {
            "curvature_limit_inv_m": None, "operating_speed_mps": None,
            "acceleration_limits": None, "stability_reserve_m": None,
            "obstacle_clearance_m": None, "goal_yaw_tolerance_rad": None,
            "reason": "Motion limits require a fixed controller and measured envelope; safety reserves and tolerances are design choices, not URDF dimensions",
            "legacy_values_not_assumed_physical": {"curvature_limit_inv_m": 2.1, "circle_radius_m": .2, "esdf_clearance_m": .15},
        },
        "ready_for_full_dataset_generation": False,
        "training_or_dataset_generation_started": False,
    }
    if len(contacts) != len(volumes):
        raise ValueError("URDF/SDF collision counts disagree; inspect the import before freezing parameters")
    sdf_mass = sum(float(link.findtext("inertial/mass")) for link in emitted_robot.findall("model/link"))
    if not np.isclose(sdf_mass, measured["mass_kg"]):
        raise ValueError("URDF/SDF total mass differs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"robot.sdf").write_text(robot_text)
    (args.output_dir/"world.sdf").write_text(world_text)
    (args.output_dir/"scout_contract.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"geometry": measured, "flat_collision_envelope": result["flat_ground_collision_envelope"],
                      "collision_count": len(volumes), "sdf_mass_kg": sdf_mass,
                      "wheel_contacts": [r for r in contacts if "wheel" in r["link"]],
                      "ready_for_full_dataset_generation": False}, indent=2))


if __name__ == "__main__":
    main()
