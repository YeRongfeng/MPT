"""Run a saved Path MeanFlow checkpoint on the shared baseline tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from dataLoader_dit import MASK_NOISE_SEED_OFFSET, build_masked_normal_input
from geometry.canonicalization import (
    canonicalize_map,
    canonicalize_pose,
    decanonicalize_trajectory,
)
from map_config import (
    CANONICAL_MAP_CONFIG,
    DENSE_TRAJECTORY_POINTS,
    MAP_CONFIG,
)
from posterior_pipeline import load_model
from path_inputs import forest_checkpoint_normals


_MODEL_CACHE: Dict[str, Any] = {}
_CANONICALIZATION_SEMANTICS = "task_midpoint_frame_padded_raster_v3"


def load_path_meanflow(checkpoint: str, device: Optional[str] = None):
    checkpoint = str(Path(checkpoint))
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = f"{checkpoint}::{device}"
    if key not in _MODEL_CACHE:
        model, _, ckpt = load_model(checkpoint, torch.device(device))
        model.eval()
        _MODEL_CACHE[key] = (model, ckpt, torch.device(device))
    return _MODEL_CACHE[key]


def plan_path_meanflow(
    task,
    *,
    checkpoint: str,
    source_seed: int,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    model, ckpt, torch_device = load_path_meanflow(checkpoint, device)
    normals = np.asarray(task.normals, dtype=np.float32)
    measured_world_normals = getattr(task, "measured_world_normals", None)
    if measured_world_normals is not None and ckpt.get("data_protocol", "legacy") == "legacy":
        normals = forest_checkpoint_normals(measured_world_normals)
    mask = np.asarray(task.mask, dtype=np.float32)
    physical_start = torch.as_tensor(
        task.start, dtype=torch.float32, device=torch_device
    )
    physical_goal = torch.as_tensor(
        task.goal, dtype=torch.float32, device=torch_device
    )
    uses_canonical_frame = (
        ckpt.get("canonicalization_semantics") == _CANONICALIZATION_SEMANTICS
    )
    if uses_canonical_frame:
        canonical_normals = canonicalize_map(
            torch.from_numpy(normals).permute(2, 0, 1).to(torch_device),
            physical_start,
            physical_goal,
            source_bounds=MAP_CONFIG.bounds,
            output_bounds=CANONICAL_MAP_CONFIG.bounds,
            output_size=CANONICAL_MAP_CONFIG.map_shape,
            normal_channels=(0, 1, 2),
        )
        canonical_mask = canonicalize_map(
            torch.from_numpy(mask).unsqueeze(0).to(torch_device),
            physical_start,
            physical_goal,
            source_bounds=MAP_CONFIG.bounds,
            output_bounds=CANONICAL_MAP_CONFIG.bounds,
            output_size=CANONICAL_MAP_CONFIG.map_shape,
            normal_channels=None,
            mode="nearest",
        )
        normals = canonical_normals.values.permute(1, 2, 0).cpu().numpy()
        mask = (
            (canonical_mask.values.squeeze(0) > 0.5)
            & (canonical_normals.valid_mask.squeeze(0) > 0.999)
        ).float().cpu().numpy()
        start = canonicalize_pose(
            physical_start, physical_start, physical_goal
        )
        goal = canonicalize_pose(
            physical_goal, physical_start, physical_goal
        )
    else:
        start = physical_start
        goal = physical_goal

    map_input = torch.from_numpy(
        build_masked_normal_input(
            normals,
            mask,
            int(source_seed) + int(task.path_id) * 1_000_003 + MASK_NOISE_SEED_OFFSET,
        )
    ).permute(2, 0, 1).float().unsqueeze(0).to(torch_device)
    scale = float(model.coordinate_scale)

    def _pose4(pose):
        out = torch.zeros(1, 4, device=torch_device)
        out[0, :2] = torch.clamp(pose[:2] / scale, -1.0, 1.0)
        out[0, 2] = torch.cos(pose[2])
        out[0, 3] = torch.sin(pose[2])
        return out

    generator = torch.Generator(device=torch_device)
    generator.manual_seed(int(source_seed) + int(task.path_id) * 1_000_003)
    noise = torch.randn(
        1,
        model.num_edges,
        2,
        generator=generator,
        device=torch_device,
    )
    with torch.no_grad():
        state = model.sample(
            map_input,
            _pose4(start),
            _pose4(goal),
            num_samples=1,
            num_steps=1,
            solver="pmf_onestep",
            reconstruct_trajectory=False,
            num_traj_points=DENSE_TRAJECTORY_POINTS,
            source_noise=noise,
            return_residual=True,
        )
        geometry = model.evaluate_trajectory_state(
            state, _pose4(start), _pose4(goal)
        )
    pose = torch.cat(
        (geometry["position"][0], geometry["yaw"][0].unsqueeze(-1)), dim=-1
    )
    if uses_canonical_frame:
        pose = decanonicalize_trajectory(
            pose, physical_start, physical_goal
        )
    path = pose.detach().cpu().numpy().astype(np.float32)
    return {
        "found": True,
        "path": path,
        # For a forward PMF spline, the decoded world yaw is atan2(p'_y, p'_x).
        "endpoint_tangent_yaw": path[[0, -1], 2].copy(),
        "curvature": geometry["curvature"][0].detach().cpu().numpy(),
        "expansions": 1,
        "failure_reason": None,
        "input": "partial_masked_normals",
        "checkpoint": checkpoint,
        "checkpoint_stage": ckpt.get("stage"),
        "canonicalization_semantics": ckpt.get("canonicalization_semantics"),
    }
