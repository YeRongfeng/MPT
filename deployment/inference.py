"""Checkpoint loading and one-path generation without training imports."""

from pathlib import Path

import numpy as np
import torch

from boundary_constrained_path import PATH_REPRESENTATION_SEMANTIC_VERSION
from dit.Models import PathMeanFlowTransformer
from geometry.canonicalization import (
    canonicalize_map,
    canonicalize_pose,
    decanonicalize_trajectory,
)
from deployment.visible_gate import select_with_visible_gate
from map_config import CANONICAL_MAP_CONFIG, DENSE_TRAJECTORY_POINTS, MAP_CONFIG, SAFETY_COST_CONFIG
from path_inputs import MASK_NOISE_SEED_OFFSET, MASK_NOISE_STD, build_masked_normal_input, forest_checkpoint_normals


CANONICALIZATION_SEMANTICS = "task_midpoint_frame_padded_raster_v3"


def load_inference_model(checkpoint_path, device):
    """Load the existing 44-D model and retain its inference metadata."""
    checkpoint = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    if checkpoint.get("data_protocol", "legacy") != "legacy":
        raise ValueError("This deployment entry point requires a legacy forest checkpoint")
    if checkpoint.get("representation_semantic_version") != PATH_REPRESENTATION_SEMANTIC_VERSION:
        raise ValueError("Checkpoint does not use the supported 44-D path representation")
    model_args = {"coordinate_scale": CANONICAL_MAP_CONFIG.half_extent}
    model_args.update({
        key: value for key, value in checkpoint.get("model_args", {}).items()
        if key in PathMeanFlowTransformer.CONFIG_KEYS
    })
    model = PathMeanFlowTransformer(**model_args).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def _prepare_inputs(model, checkpoint, device, normals, mask, start, goal, source_seed, *, visible_only):
    """Prepare one raster and pose pair for the checkpoint's coordinate frame."""
    normals = np.asarray(normals, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    if normals.shape != (*MAP_CONFIG.map_shape, 3) or mask.shape != MAP_CONFIG.map_shape:
        raise ValueError("Expected a 20 m, 100×100 normal map and matching mask")
    if not np.isfinite(normals[mask > 0.5]).all() or not np.isfinite(mask).all():
        raise ValueError("Observed normals and mask must be finite")
    start = np.asarray(start, dtype=np.float32)
    goal = np.asarray(goal, dtype=np.float32)
    if start.shape != (3,) or goal.shape != (3,) or not np.isfinite([start, goal]).all():
        raise ValueError("start and goal must be finite (x, y, yaw) poses in meters/radians")
    if np.any(np.abs(np.stack([start[:2], goal[:2]])) >= MAP_CONFIG.half_extent):
        raise ValueError("Both poses must lie inside the physical 20 m map crop")
    for label, pose in (("start", start), ("goal", goal)):
        col, row = np.floor((pose[:2] + MAP_CONFIG.half_extent) / MAP_CONFIG.resolution).astype(int)
        if mask[row, col] <= 0.5:
            raise ValueError(f"{label} lies in unknown or forbidden vehicle-center space")
    physical_start = torch.as_tensor(start, dtype=torch.float32, device=device)
    physical_goal = torch.as_tensor(goal, dtype=torch.float32, device=device)
    uses_canonical_frame = checkpoint.get("canonicalization_semantics") == CANONICALIZATION_SEMANTICS
    if visible_only and not uses_canonical_frame:
        raise ValueError("The visible gate requires a canonical-frame checkpoint")
    if uses_canonical_frame:
        if visible_only:
            # Bilinear rotation can mix hidden neighbours into a visible cell.
            # Interpolate observed normals with their weights, then renormalize
            # the weights. Bare inference retains the original interpolation.
            observed = mask > 0.5
            normals = np.concatenate((np.where(observed[..., None], normals, 0),
                                      observed[..., None]), axis=-1)
        canonical_normals = canonicalize_map(
            torch.from_numpy(normals).permute(2, 0, 1).to(device),
            physical_start, physical_goal,
            source_bounds=MAP_CONFIG.bounds,
            output_bounds=CANONICAL_MAP_CONFIG.bounds,
            output_size=CANONICAL_MAP_CONFIG.map_shape,
            normal_channels=(0, 1, 2),
        )
        canonical_mask = canonicalize_map(
            torch.from_numpy(mask).unsqueeze(0).to(device),
            physical_start, physical_goal,
            source_bounds=MAP_CONFIG.bounds,
            output_bounds=CANONICAL_MAP_CONFIG.bounds,
            output_size=CANONICAL_MAP_CONFIG.map_shape,
            normal_channels=None, mode="nearest",
        )
        values = canonical_normals.values
        if visible_only:
            values = values[:3] / values[3:].clamp_min(1e-12)
        normals = values.permute(1, 2, 0).cpu().numpy()
        mask = (
            (canonical_mask.values.squeeze(0) > 0.5)
            & (canonical_normals.valid_mask.squeeze(0) > 0.999)
        ).float().cpu().numpy()
        start_pose = canonicalize_pose(physical_start, physical_start, physical_goal)
        goal_pose = canonicalize_pose(physical_goal, physical_start, physical_goal)
    else:
        start_pose, goal_pose = physical_start, physical_goal

    map_input = torch.from_numpy(build_masked_normal_input(
        normals, mask, source_seed + MASK_NOISE_SEED_OFFSET,
        noise_std=float(checkpoint.get("mask_noise_std", MASK_NOISE_STD)),
    )).permute(2, 0, 1).float().unsqueeze(0).to(device)

    def pose_condition(pose):
        result = torch.zeros(1, 4, device=device)
        result[0, :2] = torch.clamp(pose[:2] / float(model.coordinate_scale), -1.0, 1.0)
        result[0, 2] = torch.cos(pose[2])
        result[0, 3] = torch.sin(pose[2])
        return result

    return (map_input, pose_condition(start_pose), pose_condition(goal_pose),
            physical_start, physical_goal, uses_canonical_frame)


@torch.no_grad()
def generate_path(model, checkpoint, device, normals, mask, start, goal, *, seed, path_id=0,
                  num_candidates=1, curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
                  return_diagnostics=False):
    """Generate one local path from checkpoint-native normals and a vehicle-center mask."""
    count = int(num_candidates)
    if count < 1 or count != num_candidates:
        raise ValueError("num_candidates must be a positive integer")
    curvature_limit = float(curvature_limit)
    if count > 1 and (not np.isfinite(curvature_limit) or curvature_limit < 0):
        raise ValueError("curvature_limit must be finite and nonnegative")
    source_seed = int(seed) + int(path_id) * 1_000_003
    map_input, start_condition, goal_condition, physical_start, physical_goal, uses_canonical_frame = (
        _prepare_inputs(model, checkpoint, device, normals, mask, start, goal, source_seed,
                        visible_only=count > 1)
    )
    if count == 1:
        generator = torch.Generator(device=device).manual_seed(source_seed)
        noise = torch.randn(1, model.num_edges, 2, generator=generator, device=device)
        state = model.sample(
            map_input, start_condition, goal_condition,
            num_samples=1, num_steps=1, solver="pmf_onestep",
            reconstruct_trajectory=False, num_traj_points=DENSE_TRAJECTORY_POINTS,
            source_noise=noise, return_residual=True,
        )
        batch = model.evaluate_trajectory_state(state, start_condition, goal_condition)
        geometry = {key: batch[key][0] for key in ("position", "yaw", "curvature")}
        diagnostics = {"num_candidates": 1, "selected_index": 0, "gate_passed": None}
    else:
        generator = torch.Generator(device="cpu").manual_seed(source_seed)
        noise = torch.randn(count, model.num_edges, 2, generator=generator, device="cpu").to(device)
        index, geometry, passed, scores = select_with_visible_gate(
            model, map_input, start_condition, goal_condition, noise, curvature_limit=curvature_limit)
        if return_diagnostics:
            diagnostics = {
                "num_candidates": count, "curvature_limit": curvature_limit,
                "selected_index": int(index.item()), "gate_passed": bool(passed.item()),
                "gate_passed_count": int(scores["gate_all_ok"].sum().item()),
                "peak_curvature_m_inv": float(scores["peak_curvature"][index].item()),
                "vis_min_stability_m": float(scores["vis_min_stability"][index].item()),
                "mask_violation_count": int(scores["mask_violation_count"][index].item()),
            }

    poses = torch.cat((geometry["position"], geometry["yaw"].unsqueeze(-1)), dim=-1)
    if uses_canonical_frame:
        poses = decanonicalize_trajectory(poses, physical_start, physical_goal)
    path = poses.detach().cpu().numpy().astype(np.float32)
    curvature = geometry["curvature"].float().detach().cpu().numpy()
    if not np.isfinite(path).all() or not np.isfinite(curvature).all():
        raise ValueError("Model produced a nonfinite path or curvature")
    if return_diagnostics:
        return path, curvature, diagnostics
    return path, curvature


class PathMeanFlowPlanner:
    """Keep one checkpoint resident while accepting independent map/pose requests."""

    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)
        self.model, self.checkpoint = load_inference_model(checkpoint_path, self.device)

    def plan(self, normals, mask, start, goal, *, seed=20260831, num_candidates=1,
             curvature_limit=SAFETY_COST_CONFIG.curvature_limit, return_diagnostics=False):
        """Plan from measured world-frame normals and a vehicle-center mask."""
        return generate_path(
            self.model, self.checkpoint, self.device,
            forest_checkpoint_normals(normals), mask, start, goal, seed=seed,
            num_candidates=num_candidates, curvature_limit=curvature_limit, return_diagnostics=return_diagnostics,
        )
