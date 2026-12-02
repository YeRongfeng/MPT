"""Export portable inference sources and one checkpoint without optimizer state."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "path_meanflow/__init__.py", "path_meanflow/config.py",
    "path_meanflow/geometry/__init__.py", "path_meanflow/geometry/bspline.py",
    "path_meanflow/geometry/boundary_path.py", "path_meanflow/geometry/demo_fit.py",
    "path_meanflow/geometry/canonical.py",
    "path_meanflow/perception/__init__.py", "path_meanflow/perception/raster_inputs.py",
    "path_meanflow/models/__init__.py", "path_meanflow/models/transformer.py",
    "path_meanflow/models/layers.py", "path_meanflow/models/terrain_encoder.py",
    "path_meanflow/training/__init__.py", "path_meanflow/training/checkpoints.py",
    "path_meanflow/inference/__init__.py", "path_meanflow/inference/planner.py",
    "path_meanflow/inference/visible_gate.py",
    "deployment/__init__.py", "deployment/inference.py", "deployment/maps.py", "deployment/visible_gate.py",
    "deployment/predict.py", "deployment/ros_node.py", "deployment/requirements.txt",
    "deployment/terrain_updates.py", "deployment/terrain_receiver.py",
)
CHECKPOINT_FIELDS = (
    "model_state_dict", "model_args", "representation_semantic_version", "domain",
    "canonicalization_semantics", "configuration_mask", "mask_noise_std", "safety_cost_config",
    "stage", "stage2_global_update", "demo_target_semantics", "input_mask_semantics", "mask_generation_semantics",
    "observation", "extra_obstacles", "mask_distribution",
)


def export(checkpoint, output, *, archive=False):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Bundle directory already exists: {output}")
    archive_path = output.parent / (output.name + ".tar.gz")
    if archive and archive_path.exists():
        raise FileExistsError(f"Bundle archive already exists: {archive_path}")
    from path_meanflow.training.checkpoints import CANONICALIZATION_SEMANTICS, load_checkpoint, model_from_checkpoint

    weights = load_checkpoint(checkpoint)
    model = model_from_checkpoint(weights, "cpu")
    selected = {key: weights[key] for key in CHECKPOINT_FIELDS if key in weights}
    manifest = {
        "source_checkpoint": str(checkpoint),
        "stage": weights.get("stage"),
        "source_update": weights.get("stage2_global_update"),
        "model_args": weights.get("model_args"),
        "canonicalization_semantics": weights.get("canonicalization_semantics"),
        "observation": weights.get("observation"),
        "mask_generation_semantics": weights.get("mask_generation_semantics"),
        "mask_distribution": weights.get("mask_distribution"),
        "input": {"physical_map_m": 20, "physical_grid": [100, 100], "canonical_grid": [120, 120],
                  "channels": ["normal_x", "normal_y", "normal_z", "vehicle_center_mask"],
                  "gridmap_normals": "upward unit normals in the map frame",
                  "forest_network_normals_before_task_rotation": "(-normal_x, -normal_y, normal_z)"},
        "output": {"format": "x_m, y_m, yaw_rad", "points": 200, "nfe": 1},
        "safety_cost_config": weights.get("safety_cost_config"),
        "visible_gate_supported": (weights.get("canonicalization_semantics") == CANONICALIZATION_SEMANTICS
                                   and model.terrain_decoder is None),
        "default_ros_num_candidates": 16,
        "default_curvature_limit_m_inv": 1.6,
        "terrain_mapping_protocol": "Case A: retain real tree/rock steep normals in elevation+normal layers (do not flatten trees via ground segmentation); overlay extra/dynamic obstacles in obstacle_mask",
        "physical_validation": "Optional zero-privilege visible-observation gate (visible mask, visible yaw-v5 support margin, 1001-point analytic curvature); hidden/unobserved regions are never assumed safe",
        "code_files": list(SOURCE_FILES),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mpt_bundle_", dir=output.parent) as temporary:
        bundle = Path(temporary) / output.name
        for relative in SOURCE_FILES:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        shutil.copytree(ROOT / "deployment/ros", bundle / "deployment/ros",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(ROOT / "deployment/README.md", bundle / "README.md")
        shutil.copy2(ROOT / "deployment/UAV_UGV_MAPPING.md", bundle / "UAV_UGV_MAPPING.md")
        shutil.copy2(ROOT / "deployment/ugv_verification_20261123.json", bundle / "ugv_verification_20261123.json")
        (bundle / "models").mkdir()
        torch.save(selected, bundle / "models/path_meanflow.pth")
        (bundle / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        if archive:
            temporary_archive = Path(temporary) / "bundle.tar.gz"
            with tarfile.open(temporary_archive, "w:gz") as handle:
                handle.add(bundle, arcname=output.name)
            temporary_archive.replace(archive_path)
            print(archive_path)
        bundle.replace(output)
    print(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    export(args.checkpoint, args.output, archive=args.archive)


if __name__ == "__main__":
    main()
