"""Prepare, audit and seal the CA20 data artifacts without loading models."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import pickle
import shutil

import numpy as np
from scipy.spatial.distance import cdist

from apps.data_tools.build_ca20_test_dataset import (
    BOUNDS, CACHE, COUNT, DATA, DEV, EXCLUSION_CENTER, EXCLUSION_YAW, HEADING,
    MAP_CONFIG, PACKAGE, PATHS, PORT, RADIUS, RESOLUTION, SEED, SITE_ORIGIN, SOURCE, component_fraction,
    crossed_cells_ok, development_sources, free_configuration, protected_snapshot, raw_crops_overlap, read_json,
    read_pickle, slope_degrees, slope_quantiles, write_json,
)
from apps.data_tools.generate_stability_maps import process_one_env
from path_meanflow.physics.stability_map import stability_cache_is_compatible, stability_source_map_sha256

REFERENCE = DEV / "val/env000000"
GEOMETRY = {"h": 0.22624381082183254, "min_edge": 0.13574628649309953, "max_edge": 0.13725457856524506}
SEMANTICS = "dual_scale_csf_dbscan_v2"
GRID_SHAPE = (100, 100)
SITE = "CA20 Graup"
ACCESS_POLICY = "Read-only. Stage 3 final frozen evaluation only. Training and model selection are prohibited."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_pickle(path, data):
    with path.open("wb") as stream:
        pickle.dump(data, stream, protocol=4)


def compare_schema(generated, reference, filename):
    require(generated.keys() == reference.keys(),
            f"{filename} key mismatch: {generated.keys() ^ reference.keys()}")
    for key, expected in reference.items():
        actual = generated[key]
        require(type(actual) is type(expected), f"{filename}:{key} unexpected type {type(actual)}")
        if isinstance(expected, np.ndarray):
            require(actual.shape == expected.shape and actual.dtype == expected.dtype,
                    f"{filename}:{key} schema mismatch {actual.shape} {actual.dtype}")
        if key in ("source_map", "crop", "endpoint_obstacle_filter", "obstacle_segmentation"):
            require(actual.keys() == expected.keys(), f"{filename}:{key} nested key mismatch")


def prepare_environment(directory, stem, index, count, release_stem=None):
    name = f"env{index:06d}"
    map_data = read_pickle(directory / "map.p")
    map_data.update(map_name=name, dataset_phase="test", original_map_index=index,
                    external_map_path=str((release_stem or stem).with_suffix(".pcd")),
                    source_map={"scene": stem.name, "split": "test"})
    # The package move changed only the label at a7a172c. Keep the frozen
    # on-disk value while using the current numerical implementation.
    map_data["obstacle_segmentation"]["semantics"] = SEMANTICS
    map_data["crop"]["mother_map_sample"] = read_json(stem.with_suffix(".json"))
    endpoints = {}
    for task in range(count):
        path_file = directory / f"path_{task}.p"
        path = read_pickle(path_file)
        path["map_name"] = name
        endpoints[task] = path["path"][[0, -1], :3].astype(np.float32)
        write_pickle(path_file, path)
    map_data["task_endpoints"] = endpoints
    write_pickle(directory / "map.p", map_data)
    endpoint_file = directory / "task_endpoints.json"
    if endpoint_file.exists():
        endpoint_file.unlink()  # Frozen derivative embeds this dictionary in map.p.
    status, _ = process_one_env(directory, CACHE, yaw_bins=36, yaw_weight=1.4, overwrite=True)
    require(status == "ok", f"{directory}: cache generation failed")


def inspect_environment(directory, count):
    data = read_pickle(directory / "map.p")
    tensor, mask = data["tensor"], data["obstacle_mask"]
    require(tensor.shape == (100, 100, 4) and tensor.dtype == np.float32 and np.isfinite(tensor).all(),
            f"{directory}: invalid terrain tensor")
    require(data["bounds"] == BOUNDS and data["resolution"] == RESOLUTION,
            f"{directory}: mismatched terrain geometry")
    require(data["stability_criterion_semantics"] == HEADING
            and data["channels"] == ["elevation", "normal_x", "normal_y", "normal_z"],
            f"{directory}: mismatched channels or heading semantics")
    require(data["valid_mask"].shape == GRID_SHAPE and data["valid_mask"].dtype == np.bool_
            and data["valid_mask"].all() and data["observed_mask"].shape == GRID_SHAPE
            and data["observed_mask"].dtype == np.bool_, f"{directory}: invalid terrain support")
    require(np.allclose(np.linalg.norm(tensor[..., 1:4], axis=-1), 1, atol=1e-5, rtol=0),
            f"{directory}: normals must have unit length")
    require(mask.dtype == np.float32 and mask.shape == GRID_SHAPE and np.isin(mask, (0, 1)).all(),
            f"{directory}: pcseg occupancy must be binary float32")
    segmentation = data["obstacle_segmentation"]
    reference_segmentation = read_pickle(REFERENCE / "map.p")["obstacle_segmentation"]
    require(segmentation["semantics"] == SEMANTICS and segmentation["parameters"] == reference_segmentation["parameters"]
            and segmentation["obstacle_cell_count"] == int(mask.sum())
            and segmentation["obstacle_fraction"] == int(mask.sum()) / mask.size,
            f"{directory}: pcseg metadata disagrees with frozen semantics or cell count")
    free = free_configuration(mask)
    require(set(path.name for path in directory.glob("path_*.p")) == {f"path_{i}.p" for i in range(count)},
            f"{directory}: unexpected path files")
    require(set(data["task_endpoints"]) == set(range(count)), f"{directory}: missing task endpoints")
    distinct = {tuple(poses.ravel()) for poses in data["task_endpoints"].values()}
    require(len(distinct) == count, f"{directory}: repeated start-goal task")
    collisions, clearance_conflicts, lengths = [], [], []
    for index in range(count):
        path_record = read_pickle(directory / f"path_{index}.p")
        path = path_record["path"]
        require(path.shape == (100, 3) and path.dtype == np.float64 and np.isfinite(path).all(),
                f"{directory}/path_{index}.p: invalid trajectory")
        require(path_record["stability_criterion_semantics"] == HEADING
                and path_record["map_name"] == data["map_name"] == directory.name
                and path_record["planner_map_version"] == data["planner_map_version"]
                and path_record["planner_map_request_id"] == data["planner_map_request_id"],
                f"{directory}/path_{index}.p: wrong map association")
        endpoints = data["task_endpoints"][index]
        require(endpoints.dtype == np.float32 and np.array_equal(endpoints, path[[0, -1]].astype(np.float32)),
                f"{directory}/path_{index}.p: wrong endpoint record")
        xmin, xmax, ymin, ymax = BOUNDS
        require(((path[:, :2] >= (xmin, ymin)) & (path[:, :2] < (xmax, ymax))).all(),
                f"{directory}/path_{index}.p: reference path outside its map")
        audit_path = path.astype(np.float32)
        if not crossed_cells_ok(audit_path, mask == 0, MAP_CONFIG):
            collisions.append(index)
        if not crossed_cells_ok(audit_path, free, MAP_CONFIG):
            clearance_conflicts.append(index)
        lengths.append(float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=-1).sum()))
    with np.load(directory / CACHE) as cache:
        require(stability_cache_is_compatible(
            cache, map_shape=GRID_SHAPE, resolution=RESOLUTION, yaw_bins=36, yaw_weight=1.4,
            source_map_sha256=stability_source_map_sha256(directory / "map.p"),
        ), f"{directory}: incompatible stability cache")
        for key, array in cache.items():
            require(array.dtype.kind not in "fci" or np.isfinite(array).all(),
                    f"{directory}/{CACHE}:{key}: nonfinite array")
    slope = slope_degrees(tensor[..., 1:4])
    return {
        "path_count": count, "path_lengths_m": lengths, "obstacle_fraction": segmentation["obstacle_fraction"],
        "obstacle_cell_count": segmentation["obstacle_cell_count"], "point_count": segmentation["point_count"],
        "slope_quantiles": slope_quantiles(slope),
        "largest_traversable_component_fraction": component_fraction(mask, slope),
        "relief_p01_p99_m": float(np.diff(np.quantile(tensor[..., 0], [.01, .99]))[0]),
        "obstacle_conflicting_tasks": collisions, "clearance_conflicting_tasks": clearance_conflicts,
    }


def check_smoke(candidate, environment, batch):
    from baselines.common import load_environment, load_expert_path
    from path_meanflow.training.dataset import ForestDataset

    prepare_environment(environment, candidate, int(environment.name[3:]), count=1)
    data = read_pickle(environment / "map.p")
    for filename in ("map.p", "path_0.p"):
        compare_schema(read_pickle(environment / filename), read_pickle(REFERENCE / filename), filename)
    with np.load(environment / CACHE) as cache, np.load(REFERENCE / CACHE) as reference:
        compare_schema(dict(cache), dict(reference), CACHE)
    result = inspect_environment(environment, count=1)
    training_root = batch / "reader_probe"
    training_root.mkdir()
    (training_root / "val").symlink_to(environment.parent, target_is_directory=True)
    try:
        dataset = ForestDataset(training_root, "val", extra_obstacles="none",
                                p_mask=1.0, mask_seed=SEED)
        item = dataset[0]
        require(item["cost_map"].shape == (100, 100, 36), "ForestDataset failed to load stability")
        baseline = load_environment(environment)
        require(np.array_equal(baseline["tensor"], data["tensor"])
                and load_expert_path(environment, 0).shape == (100, 3),
                "Baseline readers disagree with the saved environment")
    finally:
        (training_root / "val").unlink()
        training_root.rmdir()
    require(not result["clearance_conflicting_tasks"], "Smoke trajectory has an obstacle clearance conflict")
    write_json(batch / "verification.json", {
        "candidate": candidate.name, "reference": str(REFERENCE), "files": ["map.p", "path_0.p", CACHE],
        "same_keys_shapes_dtypes": True, "readers": ["ForestDataset via temporary val alias", "baselines.common"],
        "result": result,
    })


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_hashes(root):
    names = [path.relative_to(root).as_posix() for path in (root / "test").glob("env*/*")
             if path.suffix in (".p", ".npz")]
    names += [path.relative_to(root).as_posix() for path in (root / "generation_maps/test").glob("map_*")]
    names += ["GENERATION_CONFIG.json", "test_ca20_manifest.json", "TEST_PCSEG_AUDIT.json",
              "PROTECTED_ASSETS_BEFORE.json", "SMOKE_VERIFICATION.json"]
    files = {name: file_sha256(root / name) for name in sorted(names)}
    maps_and_caches = "".join(f"{digest}  {name}\n" for name, digest in files.items()
                              if name.startswith("test/") and name.rsplit("/", 1)[-1] in ("map.p", CACHE))
    return {
        "format": "SHA256 over the file bytes. The aggregate hashes sorted UTF-8 sha256sum lines.",
        "files": files,
        "maps_and_stability_sha256": hashlib.sha256(maps_and_caches.encode("utf-8")).hexdigest(),
    }


def frozen_queues():
    from path_meanflow.perception.uav_survey import SURVEY_SEMANTICS

    queues = {
        "Test-A": ("Static Partial", "uav_survey", "none", range(PATHS)),
        "Test-B": ("Dynamic Partial", "uav_survey_dynamic", "corridor_dynamic", range(PATHS)),
        "Test-C": ("Full Observation", "full", "none", (0,)),
    }
    return {
        key: {
            "definition": definition, "observation": mode, "extra_obstacles": extra,
            "mask_seed": SEED, "source_seed": SEED, "p_mask": 1.0,
            "survey_semantics": SURVEY_SEMANTICS if mode != "full" else None,
            "require_trajectory_clear": False,
            "task_count": COUNT * len(task_ids),
            "tasks": [[f"env{index:06d}", task] for index in range(COUNT) for task in task_ids],
        }
        for key, (definition, mode, extra, task_ids) in queues.items()
    }


def exclusion_metadata(development):
    historical = read_json(PACKAGE.parents[2] / "dataset/canonical/forest/reviewed_regions/val/map_043.json")
    require(Path(historical["source_file"]).resolve() == SOURCE.resolve()
            and historical["source_center_xy"] == list(EXCLUSION_CENTER)
            and historical["crop_yaw_deg"] == EXCLUSION_YAW, "CA20 exclusion provenance disagrees with historical map")
    sources = {
        split: dict(sorted(Counter(Path(record["source_file"]).parts[-3] for record in maps.values()).items()))
        for split, maps in development.items()
    }
    return {
        "historical_val_map_043": {
            "source_file": str(SOURCE), "center_xy": list(EXCLUSION_CENTER), "yaw_deg": EXCLUSION_YAW,
        },
        "frozen_val_map_043": development["val"]["map_043"],
        "frozen_source_site_counts": sources,
        "additional_same_tile_development_crops": [
            dict(record, split=split, map_id=map_id)
            for split, maps in development.items() for map_id, record in maps.items()
            if Path(record["source_file"]).resolve() == SOURCE.resolve()
        ],
    }


def summarize_test(rows):
    obstacle_conflicts = sum(len(row["obstacle_conflicting_tasks"]) for row in rows.values())
    clearance_conflicts = sum(len(row["clearance_conflicting_tasks"]) for row in rows.values())
    tasks = sum(row["path_count"] for row in rows.values())
    return {
        "environments": len(rows), "paths": tasks, "nonfinite_environments": 0,
        "obstacle_conflicts": obstacle_conflicts, "clearance_conflicts": clearance_conflicts,
        "obstacle_zero_conflict_rate": 1 - obstacle_conflicts / tasks,
        "clearance_zero_conflict_rate": 1 - clearance_conflicts / tasks,
        "obstacle_fraction_quantiles": dict(zip(
            ("min", "p25", "median", "p75", "p95", "max"),
            np.quantile([row["obstacle_fraction"] for row in rows.values()], [0, .25, .5, .75, .95, 1]).tolist(),
        )),
    }


def inspect_release(root, manifest):
    maps = manifest["environments"]
    expected = {f"env{index:06d}" for index in range(COUNT)}
    require(set(maps) == expected and {path.name for path in (root / "test").iterdir()} == expected,
            "Test environments do not match the exact 100 expected IDs")
    map_dir = root / "generation_maps/test"
    require({path.name for path in map_dir.iterdir()} ==
            {f"map_{index:03d}.{ext}" for index in range(COUNT) for ext in ("json", "pcd", "npz")},
            "Canonical map files do not match the exact 100 expected IDs")
    centers = np.asarray([maps[name]["center_xy"] for name in sorted(maps)])
    require(centers.shape == (COUNT, 2) and np.isfinite(centers).all(), "Invalid crop centers")
    pairwise = cdist(centers, centers)
    np.fill_diagonal(pairwise, np.inf)
    reference_centers = [EXCLUSION_CENTER, *(record["center_xy"]
                         for record in manifest["geographic_provenance"]["additional_same_tile_development_crops"])]
    development_distances = cdist(centers, reference_centers)
    require(np.min(pairwise) >= 35 and np.min(development_distances) >= 60, "Geographic exclusion violated")
    yaws = [maps[name]["yaw_deg"] for name in sorted(maps)]
    for i, j in zip(*np.where(np.triu(pairwise < math.sqrt(2) * 26, k=1))):
        require(not raw_crops_overlap(centers[i], yaws[i], centers[j], yaws[j]),
                f"CA20 padded segmentation crops overlap: {i} and {j}")
    require(np.isclose(manifest["minimum_pairwise_distance_m"], np.min(pairwise))
            and np.isclose(manifest["minimum_distance_to_val_ca20_m"], np.min(development_distances[:, 0])),
            "Geographic exclusion summary inconsistent")
    low = np.maximum(SITE_ORIGIN, manifest["sampling"]["source_bounds"]["minimum"][:2])
    high = np.minimum(np.asarray(SITE_ORIGIN) + 1000, manifest["sampling"]["source_bounds"]["maximum"][:2])
    rows = {}
    canonical_dir = DATA / "generation_maps/test"
    for index, name in enumerate(sorted(maps)):
        row = maps[name]
        stem = map_dir / f"map_{index:03d}"
        sidecar = read_json(stem.with_suffix(".json"))
        center, yaw = centers[index], row["yaw_deg"]
        angle = math.radians(yaw)
        edge = np.min(np.r_[center - low, high - center])
        require(0 <= yaw < 360 and edge >= max(18.0, 13.0 * (abs(np.cos(angle)) + abs(np.sin(angle))))
                and np.isclose(row["source_edge_distance_m"], edge)
                and 0.99 <= row["source_support_coverage"] <= 1.0
                and row["source_support_coverage"] == sidecar["source_support_coverage"],
                f"{name}: invalid source bounds, yaw or support")
        require(Path(row["source_path"]) == SOURCE and sidecar["source_file"] == str(SOURCE)
                and sidecar["source_center_xy"] == row["center_xy"] and sidecar["crop_yaw_deg"] == yaw
                and sidecar["canonical_map_index"] == index and sidecar["split"] == "test"
                and row["pcd"] == f"generation_maps/test/{stem.name}.pcd"
                and np.isclose(row["min_pairwise_dist_m"], pairwise[index].min())
                and np.isclose(row["min_dist_to_val_ca20_m"], development_distances[index, 0]),
                f"{name}: inconsistent geography or source path")
        directory = root / "test" / name
        map_data = read_pickle(directory / "map.p")
        require(map_data["source_map"] == {"scene": stem.name, "split": "test"}
                and map_data["dataset_phase"] == "test" and map_data["original_map_index"] == index
                and map_data["external_map_path"] == str(canonical_dir / f"{stem.name}.pcd")
                and map_data["crop"]["mother_map_sample"] == sidecar,
                f"{name}: inconsistent map provenance")
        segmentation = map_data["obstacle_segmentation"]
        require(segmentation["source_file"] == str(SOURCE)
                and segmentation["source_center_xy"] == row["center_xy"]
                and segmentation["crop_yaw_deg"] == yaw, f"{name}: pcseg crop provenance mismatch")
        with np.load(stem.with_suffix(".npz")) as raster:
            tensor = np.stack([raster["elevation"], -raster["normal_x"],
                               -raster["normal_y"], raster["normal_z"]], axis=-1)
            require(np.array_equal(tensor, map_data["tensor"]), f"{name}: canonical grid coordinates differ")
        result = inspect_environment(directory, PATHS)
        require(0.03 <= result["obstacle_fraction"] <= 0.45
                and result["largest_traversable_component_fraction"] >= 0.35,
                f"{name}: failed frozen candidate thresholds")
        for field in ("obstacle_fraction", "slope_quantiles", "largest_traversable_component_fraction"):
            require(row[field] == result[field], f"{name}: incorrect manifest field {field}")
        rows[name] = result
    return rows


def verify_release(root):
    protocol = read_json(root / "FROZEN_TEST_PROTOCOL.json")
    require(protocol["split"] == "test" and protocol["queues"] == frozen_queues()
            and protocol["access_policy"] == ACCESS_POLICY, "Frozen queue definition changed")
    require(protocol["sha256"] == release_hashes(root), "Frozen dataset SHA256 mismatch")
    require(read_json(root / "PROTECTED_ASSETS_BEFORE.json") == protected_snapshot(),
            "A protected train/val or release asset changed")
    manifest = read_json(root / "test_ca20_manifest.json")
    require(manifest["geographic_provenance"] == exclusion_metadata(development_sources()),
            "Development source provenance changed")
    rows = inspect_release(root, manifest)
    audit = read_json(root / "TEST_PCSEG_AUDIT.json")
    require(audit["environments"] == rows and audit["summary"] == summarize_test(rows), "PCSEG audit disagrees with files")
    require(all(path.stat().st_mode & 0o222 == 0 for path in frozen_artifact_paths(root)),
            "A frozen test asset is writable")
    return audit["summary"]


def frozen_artifact_paths(root):
    return [root, *(path for path in root.iterdir() if path.name != ".generation"
                    and path.name not in ("test", "generation_maps")),
            root / "test", root / "generation_maps", *(root / "test").rglob("*"),
            *(root / "generation_maps").rglob("*")]


def assemble_release(stage, work, development, accepted, rejected):
    map_dir = stage / "generation_maps/test"
    map_dir.mkdir(parents=True)
    test_dir = stage / "test"
    test_dir.mkdir()
    manifest = {
        "site": SITE, "opentopography_id": "OT.092021.6339.1", "source_path": str(SOURCE),
        "site_origin_xy": list(SITE_ORIGIN), "site_size_m": [1000, 1000],
        "seed": SEED, "sampling": read_json(work / "sampling.json"),
        "selection": ("Uniform tile XY and independent yaw in [0,360); seeded candidate order; "
                      "35 m spacing and disjoint 26 m CSF support for retained crops; "
                      "retain the first 100 candidates with 10 admitted paths in ascending candidate order."),
        "thresholds": {"development_exclusion_m": 60.0, "pairwise_m": 35.0,
                       "source_edge_m": 18.0, "source_support_coverage": 0.99,
                       "obstacle_fraction": [0.03, 0.45], "max_slope_degrees": 32.0,
                       "minimum_connected_fraction": 0.35, "vehicle_radius_m": RADIUS},
        "geographic_provenance": exclusion_metadata(development), "planning_rejections": rejected,
        "environments": {},
    }
    worker_attempts = {}
    for index, (candidate, environment) in enumerate(accepted):
        stem = map_dir / f"map_{index:03d}"
        for ext in (".pcd", ".npz"):
            shutil.copyfile(candidate.with_suffix(ext), stem.with_suffix(ext))
        meta = read_json(candidate.with_suffix(".json"))
        meta["canonical_map_index"] = index
        for field in ("needs_return", "needs_return_reason"):
            meta.pop(field, None)
        write_json(stem.with_suffix(".json"), meta)
        worker = environment.parents[1]
        if worker not in worker_attempts:
            attempts = read_json(worker / "experiment_manifest.json")["attempts"]
            aligned = {}
            for attempt in attempts:
                if attempt["outcome"] == "saved" and (attempt.get("sampling_profile") or {}).get(
                    "proposal"
                ) == "clear_aligned_fallback":
                    aligned.setdefault(attempt["environment_id"], []).append(attempt["path_id"])
            worker_attempts[worker] = aligned
        output = test_dir / f"env{index:06d}"
        shutil.copytree(environment, output)
        prepare_environment(output, stem, index, count=PATHS, release_stem=DATA / "generation_maps/test" / stem.name)
        manifest["environments"][output.name] = {
            "candidate": candidate.name, "sampling_attempt": meta["sampling_attempt"],
            "clear_aligned_fallback_tasks": sorted(worker_attempts[worker].get(int(environment.name[3:]), [])),
            "pcd": f"generation_maps/test/{stem.name}.pcd", "source_path": meta["source_file"],
            "center_xy": meta["source_center_xy"], "yaw_deg": meta["crop_yaw_deg"],
            **{key: meta[key] for key in ("source_edge_distance_m", "source_support_coverage",
                                         "obstacle_fraction", "slope_quantiles",
                                         "largest_traversable_component_fraction")},
        }
        if (index + 1) % 20 == 0:
            print(f"Prepared {index + 1}/{COUNT} maps and stability caches", flush=True)
    centers = np.asarray([row["center_xy"] for row in manifest["environments"].values()])
    distances = cdist(centers, centers)
    np.fill_diagonal(distances, np.inf)
    excluded = np.linalg.norm(centers - EXCLUSION_CENTER, axis=1)
    for index, row in enumerate(manifest["environments"].values()):
        row["min_pairwise_dist_m"] = float(distances[index].min())
        row["min_dist_to_val_ca20_m"] = float(excluded[index])
    manifest["minimum_pairwise_distance_m"] = float(distances.min())
    manifest["minimum_distance_to_val_ca20_m"] = float(excluded.min())
    write_json(stage / "test_ca20_manifest.json", manifest)
    rows = inspect_release(stage, manifest)
    write_json(stage / "TEST_PCSEG_AUDIT.json", {
        "trajectory_check": "Continuous saved polyline against raw pcseg and the 0.2 m eroded free mask",
        "erosion_radius_m": RADIUS, "summary": summarize_test(rows), "environments": rows,
    })
    write_json(stage / "GENERATION_CONFIG.json", {
        "ratio": [15, 9, 9.1], "parameters_m": GEOMETRY, "planner_yaml": str(PACKAGE / "params/data_generation_fixed.yaml"),
        "curvature_limit": 1.6, "heading_semantics": HEADING, "seed": SEED, "workers": 4, "ros_port": PORT,
        "trajectory_stability_d_safe_m": 0.15, "stability_cache_filename": CACHE, "yaw_bins": 36, "yaw_weight": 1.4,
        "source": str(SOURCE), "maps": {"test": COUNT}, "paths_per_map": {"test": PATHS},
        "planning": ("Canonical validation pose sampling and planner parameters with raw-LAZ pcseg occupancy, "
                     "0.2 m endpoint and continuous reference-path clearance, and up to three 30-attempt rounds per path."),
        "clear_aligned_fallback": ("On later refill batches, optionally propose start and goal from a clear straight corridor "
                                   "within the canonical final simple profile. The ROS planner still creates and validates the "
                                   "reference trajectory. Usage is logged per task."),
    })
    shutil.copyfile(work / "protected_before.json", stage / "PROTECTED_ASSETS_BEFORE.json")
    shutil.copyfile(work / "smoke/verification.json", stage / "SMOKE_VERIFICATION.json")
    require(read_json(stage / "PROTECTED_ASSETS_BEFORE.json") == protected_snapshot(),
            "A frozen asset changed during generation")
    write_json(stage / "FROZEN_TEST_PROTOCOL.json", {
        "dataset": "forest_20m_pcseg_test", "split": "test", "access_policy": ACCESS_POLICY,
        "queue_order": "Environment ID ascending, then path index ascending",
        "observation_implementation": "apps.studio.engine.observation_for with saved task endpoints and no reference path",
        "source_seed_definition": "Fixed base seed for final evaluation; reference paths are excluded from observations.",
        "queues": frozen_queues(), "sha256": release_hashes(stage),
    })


def finalize_release(work, development, accepted, rejected):
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="release-", dir=work) as temporary:
        stage = Path(temporary)
        assemble_release(stage, work, development, accepted, rejected)
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "FROZEN_TEST_PROTOCOL.json"):
            path.rename(DATA / path.name)
    # The staged diagnostics and failed candidates are temporary. The
    # selected crops, smoke receipt and rejection ledger are now in the release.
    shutil.rmtree(work)
    for path in reversed(frozen_artifact_paths(DATA)):
        path.chmod(path.stat().st_mode & ~0o222)
    print(verify_release(DATA), flush=True)
    from apps.data_tools.plot_ca20_test_dataset import plot_diagnostics
    plot_diagnostics(DATA)


def register_release():
    """Mount the sealed release independently of the development data root."""
    verify_release(DATA)
    manifest = read_json(DATA / "test_ca20_manifest.json")
    link = DEV.with_name("forest_20m_pcseg_test")
    target = f"../{DATA.name}"
    if not link.is_symlink():
        link.symlink_to(target, target_is_directory=True)
    require(link.readlink().as_posix() == target, f"Unexpected test symlink target: {link}")
    index_file = link.parent / "MANIFEST.json"
    index = read_json(index_file)
    index["datasets"][link.name] = {
        "symlink": target,
        "source_path": DATA.relative_to(DEV.parents[2]).as_posix(),
        "description": "独立 CA20 森林测试集，仅限阶段 3 最终冻结评测。禁止训练、调参和选模。",
        "site": SITE, "opentopography_id": manifest["opentopography_id"],
        "environment_counts": {"test": COUNT}, "task_counts": {"test": COUNT * PATHS},
        "total_environments": COUNT, "total_tasks": COUNT * PATHS,
        "terrain_extent_m": [20, 20], "raster_shape": list(GRID_SHAPE), "resolution_m": RESOLUTION,
        "map_channels": ["elevation", "normal_x", "normal_y", "normal_z"],
        "obstacle_mask": {"present": True, "field": "obstacle_mask", "dtype": "float32",
                          "semantics": "1 表示原始点云分割障碍，0 表示其余栅格。"},
        "stability_cache": CACHE, "generation_manifest": "test_ca20_manifest.json",
        "frozen_protocol": "FROZEN_TEST_PROTOCOL.json", "integrity_audit": "TEST_PCSEG_AUDIT.json",
        "minimum_distance_to_historical_val_ca20_m": manifest["minimum_distance_to_val_ca20_m"],
        "minimum_pairwise_distance_m": manifest["minimum_pairwise_distance_m"],
        "historical_val_map_043_ca20": manifest["geographic_provenance"]["historical_val_map_043"],
        "frozen_val_map_043": manifest["geographic_provenance"]["frozen_val_map_043"],
        "freeze_policy": "目录和核心资产不可写，协议记录文件及地图加稳定性缓存的 SHA256。",
    }
    write_json(index_file, index)
