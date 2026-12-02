"""Strict model loading and the metadata written by current training runs."""

from dataclasses import asdict
from pathlib import Path

import torch

from path_meanflow.config import SAFETY_COST_CONFIG
from path_meanflow.geometry.boundary_path import PATH_REPRESENTATION_SEMANTIC_VERSION
from path_meanflow.models.transformer import PathMeanFlowTransformer


CANONICALIZATION_SEMANTICS = "task_aligned_padded_raster"
# These tokens only describe existing checkpoint inputs. They do not dispatch
# to older training or observation implementations.
_READ_TOKENS = {
    "legacy": "forest",
    "stage2_direct_privileged_cost": "stage2",
    "gauge_fixed_first_order_projected_bridge_44d_v1": PATH_REPRESENTATION_SEMANTIC_VERSION,
    "task_midpoint_frame_padded_raster_v3": CANONICALIZATION_SEMANTICS,
    "uav_v3": "uav_survey",
    "uav": "uav_flight_observation",
    "uav_coverage_viewshed_pcseg_v3": "coverage_viewshed_pcseg",
    "uav_coverage_viewshed_pcseg_v3_demo_admitted": "survey_demo_admitted",
    "endpoint_only_uav_coverage_viewshed_pcseg_v3": "survey_endpoint_only",
    "dual_scale_csf_dbscan_v2": "dual_scale_csf_dbscan",
    "gauge_fixed_quintic_demo_fit_exact_yaw_smooth_candidates_kappa1p6_audit1001_float32_v5": "analytic_yaw_demo_fit",
    "lazy_joint_curvature_stability_fit_either_violation_v3": "joint_curvature_stability_target_fit",
    "terrain_location_ends_v1": "terrain_location_ends",
    "terrain_location_calibrated_v1": "terrain_location_calibrated",
    "joint_ends_v1": "joint_ends",
}
_MODEL_FIELDS = {
    "n_layers", "n_heads", "d_model", "d_inner", "dropout", "coordinate_scale",
    "map_channels", "map_norm", "trajectory_decoder", "location_conditioning", "location_raw_map",
}


def checkpoint_metadata(raw):
    """Translate published metadata without mutating the loaded checkpoint."""
    metadata = {key: _READ_TOKENS.get(value, value) if isinstance(value, str) else value
                for key, value in raw.items()}
    metadata["domain"] = metadata.pop("data_protocol", metadata.get("domain", "forest"))
    if "mask_source" in metadata:
        metadata["observation"] = metadata.pop("mask_source")
    if "enable_extra_obstacles" in metadata:
        enabled = metadata.pop("enable_extra_obstacles")
        mode = "safe_off_route" if metadata.get("stage") == "stage1" else "corridor_dynamic"
        metadata["extra_obstacles"] = mode if enabled else "none"
    args = raw.get("model_args", {})
    if args.get("use_radial_output"):
        raise ValueError("Checkpoint uses an unsupported radial path representation")
    metadata["model_args"] = {
        key: _READ_TOKENS.get(value, value) if isinstance(value, str) else value
        for key, value in args.items() if key in _MODEL_FIELDS
    }
    return metadata


def load_checkpoint(path, device="cpu"):
    return checkpoint_metadata(torch.load(Path(path), map_location=device, weights_only=False))


def model_from_checkpoint(checkpoint, device):
    if checkpoint["domain"] != "forest":
        raise ValueError("Expected a forest checkpoint")
    if checkpoint.get("representation_semantic_version") != PATH_REPRESENTATION_SEMANTIC_VERSION:
        raise ValueError("Expected a boundary-constrained 44-D path checkpoint")
    model = PathMeanFlowTransformer(**checkpoint["model_args"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


def save_checkpoint(path, model, model_args, **metadata):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(dict(metadata, model_state_dict=model.state_dict(), model_args=model_args,
                    domain="forest", representation_semantic_version=PATH_REPRESENTATION_SEMANTIC_VERSION,
                    canonicalization_semantics=CANONICALIZATION_SEMANTICS,
                    safety_cost_config=metadata.get("safety_cost_config", asdict(SAFETY_COST_CONFIG))), temporary)
    temporary.replace(path)
