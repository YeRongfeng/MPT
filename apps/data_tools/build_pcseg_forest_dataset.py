"""Derive train/val maps and an offline clearance audit from the frozen forest."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import shutil
import sys

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from path_meanflow.physics.stability_map import (
    stability_cache_is_compatible,
    stability_source_map_sha256,
)
from path_meanflow.geometry.pointcloud_seg import _crop_local, segment_pointcloud_obstacles
from path_meanflow.config import MAP_YAW_BINS, SAFETY_COST_CONFIG, STABILITY_MAP_FILENAME
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle
from path_meanflow.geometry.raster import polyline_cells


SOURCE = ROOT / "data/forest_hab_15_9_9p1_yaw_v5_20261104"
OUTPUT = ROOT / "data/forest_hab_15_9_9p1_yaw_v5_pcseg_20261201"
SPLITS = ("train", "val")


def same_bits(first, second):
    return first.dtype == second.dtype and first.shape == second.shape and first.tobytes() == second.tobytes()


def bind_stability(source, output, shape, resolution):
    source_map = source / "map.p"
    output_map = output / "map.p"
    options = dict(map_shape=shape, resolution=resolution, yaw_bins=MAP_YAW_BINS,
                   yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight)
    with np.load(source / STABILITY_MAP_FILENAME) as cached:
        if not stability_cache_is_compatible(
            cached, source_map_sha256=stability_source_map_sha256(source_map), **options
        ):
            raise ValueError(f"Incompatible source stability cache: {source}")
        arrays = {key: cached[key] for key in cached.files}
    output_hash = stability_source_map_sha256(output_map)
    arrays["source_map_sha256"] = np.asarray(output_hash)
    np.savez_compressed(output / STABILITY_MAP_FILENAME, **arrays)
    with np.load(output / STABILITY_MAP_FILENAME) as derived:
        if not stability_cache_is_compatible(derived, source_map_sha256=output_hash, **options):
            raise ValueError(f"Incompatible derived stability cache: {output}")
        for key, array in arrays.items():
            if not same_bits(array, derived[key]):
                raise ValueError(f"Stability array changed: {output}/{key}")


def path_has_clearance(path, free_configuration, bounds, resolution):
    pixels, within = polyline_cells(path, free_configuration.shape, bounds, resolution)
    return within and bool(free_configuration[pixels].all())


def build_environment(source, output, metadata, xyz):
    with (source / "map.p").open("rb") as handle:
        map_data = pickle.load(handle)
    bounds, resolution = tuple(map_data["bounds"]), float(map_data["resolution"])
    if not len(xyz):
        raise ValueError(f"Empty raw LAZ crop: {source}")
    segmentation = segment_pointcloud_obstacles(xyz, bounds=bounds, resolution=resolution)
    obstacle_mask = segmentation["obstacle_mask"]
    if obstacle_mask.shape != map_data["tensor"].shape[:2]:
        raise ValueError(f"Point cloud raster and terrain have different shapes: {source}")
    output.mkdir(parents=True)
    eroded = erode_mask_for_vehicle(segmentation["free_mask"], vehicle_radius_meters=0.2,
                                    resolution=resolution)
    conflicts, task_endpoints = [], {}
    for path_file in sorted(source.glob("path_*.p")):
        with path_file.open("rb") as handle:
            path = np.asarray(pickle.load(handle)["path"], dtype=np.float32)
        task_endpoints[int(path_file.stem.split("_")[-1])] = path[[0, -1], :3].copy()
        if not path_has_clearance(path, eroded, bounds, resolution):
            conflicts.append(path_file.name)

    map_data["task_endpoints"] = task_endpoints
    map_data["obstacle_mask"] = obstacle_mask
    map_data["obstacle_segmentation"] = dict(
        segmentation["metadata"], source_file=metadata["source_file"],
        source_center_xy=metadata["source_center_xy"], crop_yaw_deg=metadata["crop_yaw_deg"],
    )
    with (output / "map.p").open("xb") as handle:
        pickle.dump(map_data, handle, protocol=4)
    with (output / "map.p").open("rb") as handle:
        if not same_bits(pickle.load(handle)["tensor"], map_data["tensor"]):
            raise ValueError(f"Terrain tensor changed: {output}")
    bind_stability(source, output, obstacle_mask.shape, resolution)
    for entry in source.iterdir():
        if entry.name in {"map.p", STABILITY_MAP_FILENAME}:
            continue
        if entry.is_dir():
            (output / entry.name).symlink_to(entry.resolve(), target_is_directory=True)
        else:
            os.link(entry, output / entry.name)
    return {
        "obstacle_fraction": segmentation["metadata"]["obstacle_fraction"],
        "obstacle_cell_count": segmentation["metadata"]["obstacle_cell_count"],
        "point_count": len(xyz),
        "path_count": len(task_endpoints), "conflicting_paths": conflicts,
    }


def build(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise FileExistsError(f"Choose a new directory outside the source dataset: {output}")
    jobs = defaultdict(list)
    for split in SPLITS:
        envs = sorted((source / split).glob("env[0-9]*"))
        if len(envs) != 100:
            raise ValueError(f"Expected 100 {split} environments, found {len(envs)}")
        for env in envs:
            index = int(env.name[3:])
            meta = json.loads((source / "generation_maps" / split / f"map_{index:03d}.json").read_text())
            jobs[meta["source_file"]].append((split, env, meta))

    staging = output.with_name(f".{output.name}.building-{os.getpid()}")
    staging.mkdir(parents=True)
    rows = {split: {} for split in SPLITS}
    try:
        for laz, environments in jobs.items():
            # Stream each large tile once and keep only the compact padded crops.
            crops = [[] for _ in environments]
            with laspy.open(laz, laz_backend=laspy.LazBackend.Lazrs) as reader:
                for chunk in reader.chunk_iterator(500_000):
                    xyz = np.column_stack((chunk.x, chunk.y, chunk.z))
                    low, high = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
                    for pieces, (_, _, meta) in zip(crops, environments):
                        center = np.asarray(meta["source_center_xy"])
                        if np.all(low - 19 <= center) and np.all(center <= high + 19):
                            local = _crop_local(xyz, center, meta["crop_yaw_deg"], 13.0)
                            if len(local):
                                pieces.append(local)
            for (split, env, meta), pieces in zip(environments, crops):
                points = np.concatenate(pieces) if pieces else np.empty((0, 3))
                rows[split][env.name] = build_environment(env, staging / split / env.name, meta, points)
            print(f"{Path(laz).name}: {len(environments)} environments complete", flush=True)

        for entry in source.iterdir():
            if entry.name not in SPLITS:
                if entry.is_dir():
                    (staging / entry.name).symlink_to(entry.resolve(), target_is_directory=True)
                else:
                    os.link(entry, staging / entry.name)
        summary = {}
        for split, split_rows in rows.items():
            fractions = [row["obstacle_fraction"] for row in split_rows.values()]
            paths = sum(row["path_count"] for row in split_rows.values())
            conflicts = sum(len(row["conflicting_paths"]) for row in split_rows.values())
            summary[split] = {
                "environments": len(split_rows), "paths": paths, "conflicts": conflicts,
                "zero_conflict_rate": 1 - conflicts / paths,
                "obstacle_fraction_quantiles": dict(zip(
                    ("min", "p25", "median", "p75", "p95", "max"),
                    np.quantile(fractions, (0, .25, .5, .75, .95, 1)).tolist(),
                )),
            }
        (staging / "PCSEG_AUDIT.json").write_text(json.dumps({
            "source": str(source), "erosion_radius_m": 0.2,
            "trajectory_check": "continuous historical path polyline in the physical raster",
            "tensor_and_stability_bitwise_verified": True,
            "summary": summary, "environments": rows,
        }, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), indent=2))
