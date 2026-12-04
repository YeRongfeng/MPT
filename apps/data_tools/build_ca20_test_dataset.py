"""Build the frozen CA20 forest holdout using the canonical ROS planner."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import pickle
import socket
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import label

from path_meanflow.config import MAP_CONFIG, STABILITY_MAP_FILENAME
from path_meanflow.geometry.pointcloud_seg import _crop_local, segment_pointcloud_obstacles
from path_meanflow.geometry.raster import crossed_cells_ok
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle
from path_meanflow.physics.stability_map import STABILITY_MAP_SEMANTIC_VERSION


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/datasets/forest_test_ca20"
DEV = ROOT / "data/datasets/forest_dev"
DIAGNOSTICS = ROOT / "simulation/benchmarks/ca20_heldout/dataset"
PLANNER = Path("/home/sdu/uneven_planner")
PACKAGE = PLANNER / "src/uneven_planner/plan_manager"
SCRIPTS = PACKAGE / "scripts"
SOURCE = PLANNER / "dataset/external/forest/forest_ca20_graup/raw/729000_4366000.laz"
PROTECTED = (DEV, ROOT / "data/releases", PLANNER / "dataset/canonical/forest/reviewed_regions")
EXCLUSION_CENTER = (729539.6771428571, 4366272.643030563)
EXCLUSION_YAW = 145.5
SITE_ORIGIN = (729000.0, 4366000.0)
BOUNDS = MAP_CONFIG.bounds
RESOLUTION, RADIUS = MAP_CONFIG.resolution, 0.2
SEED = 20261202
COUNT, PATHS = 100, 10
PORT = 11422
CACHE = STABILITY_MAP_FILENAME
HEADING = STABILITY_MAP_SEMANTIC_VERSION
QUALITY_POLICY = "terrain20m_base4_rawpcd"
RUNTIME_ENV = {
    "TMPDIR": "/home/sdu/tmp",
    "MPLCONFIGDIR": "/home/sdu/tmp/matplotlib",
    "ROS_HOME": "/home/sdu/tmp/ros_ca20",
    "ROS_LOG_DIR": "/home/sdu/tmp/ros_ca20/log",
    "ROS_MASTER_URI": f"http://127.0.0.1:{PORT}",
    "ROS_HOSTNAME": "127.0.0.1",
    "MPLBACKEND": "Agg",
    "CUDA_VISIBLE_DEVICES": "",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}



def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def protected_snapshot():
    """Record file identities and write-sensitive metadata without opening data."""
    result = {}
    for root in PROTECTED:
        for path in [root, *sorted(root.rglob("*"))]:
            info = path.lstat()
            fields = [info.st_dev, info.st_ino, info.st_mode, info.st_size,
                      info.st_mtime_ns, info.st_ctime_ns, info.st_nlink]
            if path.is_symlink():
                fields.append(os.readlink(path))
            result[str(path)] = fields
    return result


def development_sources():
    result = {}
    for split in ("train", "val"):
        maps = {}
        for file in sorted((DEV / "generation_maps" / split).glob("map_*.json")):
            document = read_json(file)
            maps[file.stem] = {
                "source_file": document["source_file"],
                "center_xy": document["source_center_xy"],
                "yaw_deg": document["crop_yaw_deg"],
            }
        if len(maps) != COUNT:
            raise ValueError(f"Expected {COUNT} frozen {split} map sidecars")
        result[split] = maps
    return result


def slope_degrees(normals):
    return np.degrees(np.arctan2(np.linalg.norm(normals[..., :2], axis=-1),
                                 np.abs(normals[..., 2])))


def slope_quantiles(slope):
    return dict(zip(("median", "p95", "maximum"), np.quantile(slope, [.5, .95, 1]).tolist()))


def free_configuration(mask):
    return erode_mask_for_vehicle(1.0 - mask, vehicle_radius_meters=RADIUS,
                                  resolution=RESOLUTION) > 0.5


def component_fraction(mask, slope):
    components, count = label(free_configuration(mask) & (slope <= 32.0))
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    sizes[0] = 0
    return float(sizes.max() / mask.size)


def raw_crops_overlap(center_a, yaw_a, center_b, yaw_b):
    """Check the actual rotated 26 m CSF support squares for shared area."""
    delta = np.asarray(center_b) - center_a
    if np.linalg.norm(delta) >= math.sqrt(2) * 26.0:
        return False

    def basis(yaw):
        cosine, sine = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        return np.array([[cosine, sine], [-sine, cosine]])

    basis_a, basis_b = basis(yaw_a), basis(yaw_b)
    axes = np.vstack((basis_a, basis_b))
    reach = 13.0 * (np.abs(axes @ basis_a.T).sum(axis=1)
                    + np.abs(axes @ basis_b.T).sum(axis=1))
    return bool(np.all(np.abs(axes @ delta) < reach))


def sample_candidates(work, required, development, rejected=None):
    """Yield screened candidates in RNG order with all 26 m padded crops disjoint."""
    sys.path.insert(0, str(SCRIPTS))
    from build_approved_canonical_maps import processing_args
    from prepare_laz_terrain_map import write_binary_pcd
    from sample_laz_mother_map import (
        build_surface, grid_coverage, load_surface_points, metadata_for, save_npz, select_local_points,
    )
    from terrain_map_quality import evaluate

    args = processing_args(SOURCE, SimpleNamespace(
        domain="forest", size=20.0, resolution=RESOLUTION, fit_radius=0.9,
        surface_cell_size=1.0, ground_band_below=0.25, ground_band_above=0.35,
        envelope_outlier=0.75, direct_fit_min_points=5, planner_surface_resolution=0.05,
        raw_below_surface_tolerance=1.0, raw_above_surface_tolerance=50.0,
        coverage_resolution=1.0, yrf_coarse_resolution=0.2, yrf_voxel_size=0.1,
        yrf_lower_envelope_filter_size=3,
    ), "CA20 Graup", "als")
    print(f"Reading {SOURCE}", flush=True)
    points, *source_info = load_surface_points(str(SOURCE))
    source_bounds = source_info[1]
    x_order = np.argsort(points[:, 0], kind="stable")
    sorted_x = points[x_order, 0]
    site_origin = np.asarray(SITE_ORIGIN)
    low = np.maximum(site_origin, source_bounds["minimum"][:2])
    high = np.minimum(site_origin + 1000, source_bounds["maximum"][:2])
    rng = np.random.default_rng(SEED)
    candidate_dir = work / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    dev_centers = [item["center_xy"] for split in development.values() for item in split.values()
                   if Path(item["source_file"]).resolve() == SOURCE.resolve()]
    exclusion = np.array([EXCLUSION_CENTER, *dev_centers])
    # Completed candidates reserve their terrain. Pending candidates also reserve
    # it until their whole planning batch resolves.
    accepted, accepted_yaws = [], []
    rejected = rejected if rejected is not None else set()
    reasons = Counter()
    for attempt in range(1, 200001):
        center = rng.uniform(low + 18.0, high - 18.0)
        degrees = float(rng.uniform(0.0, 360.0))
        yaw = math.radians(degrees)
        edge_distance = float(np.min(np.r_[center - low, high - center]))
        if edge_distance < 13.0 * (abs(np.cos(yaw)) + abs(np.sin(yaw))):
            reasons["padded_crop_outside_source"] += 1
            continue
        if np.min(np.linalg.norm(exclusion - center, axis=1)) < 60.0:
            reasons["development_or_requested_exclusion"] += 1
            continue
        index = len(accepted)
        stem = candidate_dir / f"map_{index:03d}"
        meta_file = stem.with_suffix(".json")
        if meta_file.exists() and meta_file.with_suffix(".pcseg.npz").is_file():
            metadata = read_json(meta_file)
            if metadata["sampling_attempt"] == attempt:
                if metadata["source_center_xy"] != center.tolist() or metadata["crop_yaw_deg"] != degrees:
                    raise ValueError(f"Cached candidate diverges from the seeded stream: {stem}")
                accepted.append(center)
                accepted_yaws.append(degrees)
                yield stem
                if len(accepted) >= required():
                    break
            else:
                reasons["previously_scanned"] += 1
            continue

        if accepted:
            active = [i for i in range(len(accepted)) if i not in rejected]
            distances = np.linalg.norm(np.asarray(accepted)[active] - center, axis=1)
            if np.any(distances < 35.0) or any(
                raw_crops_overlap(center, degrees, accepted[active[i]], accepted_yaws[active[i]])
                for i in np.flatnonzero(distances < math.sqrt(2) * 26.0)
            ):
                reasons["candidate_spacing"] += 1
                continue

        start, end = sorted_x.searchsorted([center[0] - 19.0, center[0] + 19.0])
        indices = x_order[start:end]
        indices = indices[np.abs(points[indices, 1] - center[1]) <= 19.0]
        nearby = points[np.sort(indices)]
        exact, padded = select_local_points(nearby, center, yaw, 20.0, args.fit_radius)
        coverage = grid_coverage(exact, 20.0, args.coverage_resolution)
        if coverage < 0.99:
            reasons["insufficient_raw_support"] += 1
            continue
        xyz = _crop_local(nearby, center, degrees, 13.0)
        segmented = segment_pointcloud_obstacles(xyz, bounds=BOUNDS, resolution=RESOLUTION)
        fraction = segmented["metadata"]["obstacle_fraction"]
        if not 0.03 <= fraction <= 0.45:
            reasons["obstacle_fraction"] += 1
            continue
        surface = build_surface(exact, padded, args)
        slope = slope_degrees(surface["normals"].astype(np.float32))
        traversable = component_fraction(segmented["obstacle_mask"], slope)
        if traversable < 0.35:
            reasons["traversable_component"] += 1
            continue
        if not surface["valid"].all() or not np.isfinite(surface["planner_xyz"]).all():
            raise ValueError(f"Invalid canonical surface at candidate draw {attempt}")
        save_npz(stem.with_suffix(".npz"), surface, args, center, yaw)
        write_binary_pcd(stem.with_suffix(".pcd"), surface["planner_xyz"], surface["planner_normals"])
        metadata = metadata_for(surface, len(exact), coverage, center, yaw, source_info, args)
        metadata["processing"]["sampling"] = "uniform tile XY with independent uniform yaw"
        metadata.update(
            canonical_map=True, split="test", canonical_map_index=index, sampling_attempt=attempt,
            crop_yaw_deg=degrees, source_edge_distance_m=edge_distance,
            obstacle_fraction=fraction, largest_traversable_component_fraction=traversable,
            slope_quantiles=slope_quantiles(slope),
        )
        write_json(meta_file, metadata)
        quality = evaluate(str(stem.with_suffix(".npz")))
        quality.pop("path", None)
        quality["policy_version"] = QUALITY_POLICY
        metadata["quality"] = quality
        write_json(meta_file, metadata)
        segmentation_metadata = dict(segmented["metadata"], source_file=str(SOURCE),
                                     source_center_xy=center.tolist(), crop_yaw_deg=degrees)
        np.savez_compressed(stem.with_suffix(".pcseg.npz"), mask=segmented["obstacle_mask"],
                            metadata=json.dumps(segmentation_metadata))
        accepted.append(center)
        accepted_yaws.append(degrees)
        print(f"Candidate {index:03d} at draw {attempt}: obstacle={fraction:.3f}, "
              f"connected={traversable:.3f}", flush=True)
        yield stem
        if len(accepted) >= required():
            break
    else:
        raise RuntimeError(f"CA20 candidate stream exhausted at {len(accepted)} screened crops")
    write_json(work / "sampling.json", {"screened_candidates": len(accepted), "last_draw": attempt,
                                       "rejections": reasons, "source_bounds": source_bounds})


def build_launch(batch, candidates, paths, workers):
    """Reuse the canonical launch, changing just the Python worker entrypoint."""
    source = PACKAGE / "launch/terrain_dataset_generation.launch"
    tree = ET.parse(source)
    generator = tree.find("./node[@name='terrain_dataset_generator']")
    generator.set("launch-prefix", f"{sys.executable} {Path(__file__).with_name('ca20_planner_worker.py')}")
    worker_launch = batch / "worker.launch"
    tree.write(worker_launch, encoding="utf-8")
    launch = ET.Element("launch")
    layouts = []
    for worker_id, stems in enumerate(np.array_split(candidates, workers)):
        start = int(stems[0].name.split("_")[-1])
        directory = batch / f"worker{worker_id}"
        directory.mkdir(exist_ok=True)
        layouts.append((directory, list(stems)))
        group = ET.SubElement(launch, "group", ns=f"ca20_worker_{worker_id}")
        include = ET.SubElement(group, "include", file=str(worker_launch))
        map_pool = ",".join(str(stem.with_suffix(".pcd")) for stem in stems)
        options = {
            "num_environments": len(stems), "start_env_id": start,
            "train_paths_per_env": 0, "val_paths_per_env": paths, "start_phase": "val",
            "dataset_dir": directory, "external_map_path": stems[0].with_suffix(".pcd"),
            "external_map_paths": map_pool, "train_external_map_paths": map_pool,
            "val_external_map_paths": map_pool, "external_map_is_canonical": "true",
            "canonical_primary_scene_count": len(stems), "canonical_pool_start_env_id": start,
            "external_map_fixed_yaw_deg": 0.0, "crop_min_coverage": 0.97, "crop_max_attempts": 1,
            "external_domain": "forest", "train_external_site_id": "CA20 Graup",
            "val_external_site_id": "CA20 Graup", "generation_random_seed": SEED,
            "enable_rviz": "false", "publish_delay": 0.002, "map_ready_delay": 0.1,
        }
        for key, value in options.items():
            ET.SubElement(include, "arg", name=key, value=str(value))
    launch_file = batch / "batch.launch"
    ET.ElementTree(launch).write(launch_file, encoding="utf-8")
    return launch_file, layouts


def stop_launch(process):
    # roslaunch owns per-node process groups. Let it stop its own children.
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=45)


def completed_worker(directory):
    try:
        return read_json(directory / "experiment_manifest.json")["status"] == "completed"
    except (OSError, json.JSONDecodeError):
        return False


def plan_batch(batch, candidates, paths, workers):
    partitions = np.array_split(candidates, min(workers, len(candidates)))
    previous = [(batch / f"worker{index}", list(stems)) for index, stems in enumerate(partitions)]
    if batch.exists() and all(completed_worker(directory) for directory, _ in previous):
        return batch_outcomes(previous, paths)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", PORT))
    batch.mkdir(exist_ok=True)
    # Resume at whole-environment boundaries so each candidate starts with
    # its original seed. Keep completed candidates and deterministic returns.
    for directory, _ in previous:
        for environment in (directory / "val").glob("env*"):
            paths_found = len(list(environment.glob("path_*.p")))
            if paths_found < paths and not (environment / "needs_return.json").is_file():
                previous_dir = directory / "interrupted"
                previous_dir.mkdir(exist_ok=True)
                environment.rename(previous_dir / f"{environment.name}-{time.time_ns()}")
        manifest = directory / "experiment_manifest.json"
        if manifest.exists():
            manifest.rename(directory / f"experiment_manifest-interrupted-{time.time_ns()}.json")
    launch, layouts = build_launch(batch, candidates, paths, len(partitions))
    command = ["bash", "-c", 'source "$1" && exec roslaunch "$2"',
               "ca20", str(PLANNER / "devel/setup.bash"), str(launch)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))))
    manifests = [directory / "experiment_manifest.json" for directory, _ in layouts]
    with (batch / "launch.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            with Path(log.name).open(errors="replace") as monitor:
                while True:
                    output = monitor.read()
                    results = [read_json(file) if file.exists() else {} for file in manifests]
                    states = [result.get("status") for result in results]
                    if all(state == "completed" for state in states):
                        break
                    worker_crashed = re.search(r"terrain_dataset_generator-\d+\] process has died", output)
                    if (process.poll() is not None or worker_crashed
                            or any(state in ("failed", "interrupted") for state in states)):
                        raise RuntimeError(f"CA20 planner exited unexpectedly, states={states}. See {log.name}")
                    time.sleep(2)
        finally:
            stop_launch(process)
    return batch_outcomes(layouts, paths)


def batch_outcomes(layouts, paths):
    outcomes = []
    for directory, stems in layouts:
        for stem in stems:
            index = int(stem.name.split("_")[-1])
            environment = directory / "val" / f"env{index:06d}"
            marker = environment / "needs_return.json"
            if marker.exists():
                outcomes.append((stem, None, read_json(marker)["reason"]))
            elif len(list(environment.glob("path_*.p"))) == paths:
                outcomes.append((stem, environment, None))
            else:
                raise RuntimeError(f"CA20 worker completed with missing artifacts: {environment}")
    return outcomes


def run_generation(action, work, development):
    if action == "smoke":
        from apps.data_tools.audit_ca20_test_dataset import check_smoke

        candidate, = sample_candidates(work, lambda: 1, development)
        batch = work / "smoke"
        (_, environment, reason), = plan_batch(batch, [candidate], paths=1, workers=1)
        if reason:
            raise RuntimeError(f"First smoke candidate rejected: {reason}")
        check_smoke(candidate, environment, batch)
        print("Smoke contract and both loaders passed", flush=True)
        return

    if not (work / "smoke/verification.json").is_file():
        raise RuntimeError("Run the single-environment smoke verification first")
    target = COUNT
    accepted, rejected = [], []
    rejected_indices = set()
    stream = sample_candidates(work, lambda: target, development, rejected_indices)
    seen = 0
    while len(accepted) < COUNT:
        batch_candidates = [next(stream) for _ in range(target - seen)]
        batch = work / f"batch_{seen:03d}"
        print(f"Planning candidates {seen:03d} through {target - 1:03d}", flush=True)
        for stem, environment, reason in plan_batch(batch, batch_candidates, paths=PATHS, workers=4):
            if reason:
                rejected.append({"candidate": stem.name, "reason": reason})
                rejected_indices.add(int(stem.name.split("_")[-1]))
            else:
                accepted.append((stem, environment))
        seen = target
        target += COUNT - len(accepted)
        print(f"{len(accepted)}/{COUNT} candidates complete, {len(rejected)} rejected", flush=True)
    next(stream, None)
    from apps.data_tools.audit_ca20_test_dataset import finalize_release
    finalize_release(work, development, accepted, rejected)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["sample-smoke", "smoke", "build", "verify", "register"])
    action = parser.parse_args().step
    work = DATA / ".generation"
    if action in ("verify", "register"):
        from apps.data_tools.audit_ca20_test_dataset import register_release, verify_release

        if action == "register":
            register_release()
        else:
            print(json.dumps(verify_release(DATA), indent=2))
        return
    if (DATA / "FROZEN_TEST_PROTOCOL.json").exists():
        raise FileExistsError(f"Dataset is already frozen: {DATA}")
    os.environ.update(RUNTIME_ENV)
    for name in ("TMPDIR", "MPLCONFIGDIR", "ROS_LOG_DIR"):
        Path(RUNTIME_ENV[name]).mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    snapshot = work / "protected_before.json"
    if not snapshot.exists():
        write_json(snapshot, protected_snapshot())
    development = development_sources()
    if action == "sample-smoke":
        list(sample_candidates(work, lambda: 1, development))
    else:
        run_generation(action, work, development)


if __name__ == "__main__":
    main()
