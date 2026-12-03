"""Run a saved Path MeanFlow checkpoint on the shared baseline tasks."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional

import numpy as np
import torch

from path_meanflow.perception.raster_inputs import MASK_NOISE_SEED_OFFSET, build_masked_normal_input
from path_meanflow.geometry.canonical import (
    canonicalize_map,
    canonicalize_pose,
    decanonicalize_trajectory,
)
from path_meanflow.config import (
    CANONICAL_MAP_CONFIG,
    MAP_CONFIG,
)
from path_meanflow.inference.planner import CANONICALIZATION_SEMANTICS, load_inference_model
from path_meanflow.perception.raster_inputs import forest_checkpoint_normals


_MODEL_CACHE: Dict[str, Any] = {}


def load_path_meanflow(checkpoint: str, device: Optional[str] = None):
    checkpoint = str(Path(checkpoint))
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = f"{checkpoint}::{device}"
    if key not in _MODEL_CACHE:
        model, ckpt = load_inference_model(checkpoint, torch.device(device))
        _MODEL_CACHE[key] = (model, ckpt, torch.device(device))
    return _MODEL_CACHE[key]


def plan_path_meanflow(
    task,
    *,
    checkpoint: str,
    source_seed: int,
    device: Optional[str] = None,
    num_candidates: int = 1,
) -> Dict[str, Any]:
    model, ckpt, torch_device = load_path_meanflow(checkpoint, device)
    if getattr(task, "observed_mask", None) is not None:
        return _plan_canonical_observation(task, model, ckpt, torch_device, source_seed, num_candidates)
    normals = np.asarray(task.normals, dtype=np.float32)
    measured_world_normals = getattr(task, "measured_world_normals", None)
    if measured_world_normals is not None:
        normals = forest_checkpoint_normals(measured_world_normals)
    mask = np.asarray(task.mask, dtype=np.float32)
    physical_start = torch.as_tensor(
        task.start, dtype=torch.float32, device=torch_device
    )
    physical_goal = torch.as_tensor(
        task.goal, dtype=torch.float32, device=torch_device
    )
    uses_canonical_frame = (
        ckpt.get("canonicalization_semantics") == CANONICALIZATION_SEMANTICS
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
        state = model.sample_one_step(
            map_input, _pose4(start), _pose4(goal), source_noise=noise, return_state=True,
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


@torch.inference_mode()
def _plan_canonical_observation(task, model, checkpoint, device, source_seed, count):
    from path_meanflow.inference.planner import _prepare_inputs
    from path_meanflow.inference.visible_gate import (
        _select, sample_batch_candidates, score_visible_candidates,
    )

    started = perf_counter()
    seed = int(source_seed) + int(task.path_id) * 1_000_003
    try:
        map_input, start, goal, world_start, world_goal, canonical = _prepare_inputs(
            model, checkpoint, device, task.visible_normals, task.mask, task.start, task.goal, seed,
            visible_only=count > 1,
        )
    except ValueError as exc:
        if "lies in unknown or forbidden vehicle-center space" not in str(exc):
            raise
        return dict(found=False, path=None, expansions=0, failure_reason="occupied_endpoint",
                    input="canonical_visible_normals", setup_time_ms=(perf_counter()-started)*1000,
                    query_time_ms=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    setup_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    rng_device = "cpu" if count > 1 else device
    rng = torch.Generator(device=rng_device).manual_seed(seed)
    noise = torch.randn(count, model.num_edges, 2, generator=rng, device=rng_device).to(device)
    gate_count = None
    if count == 1:
        state = model.sample_one_step(map_input, start, goal, source_noise=noise, return_state=True)
        geometry = model.evaluate_trajectory_state(state, start, goal)
        audit = model.audit_trajectory_state_curvature(state, start, goal)
        index, found = 0, True
    else:
        geometry, audit = sample_batch_candidates(model, map_input, start, goal, noise)
        scores = score_visible_candidates(map_input, geometry, audit)
        selection, passed = _select(scores)
        index, found = int(selection.item()), bool(passed.item())
        gate_count = int(scores["gate_all_ok"].sum().item())
    pose = torch.cat((geometry["position"][index], geometry["yaw"][index, :, None]), dim=1)
    if canonical:
        pose = decanonicalize_trajectory(pose, world_start, world_goal)
    path = pose.cpu().numpy()
    curvature = geometry["curvature"][index].cpu().numpy()
    audit = audit[index].cpu().numpy()
    if not (np.isfinite(path).all() and np.isfinite(audit).all()):
        found = False
        reason = "nonfinite_path"
    else:
        reason = None if found else "visible_gate_rejected"
    return dict(found=found, path=path if found else None, expansions=count,
                input="canonical_visible_normals", failure_reason=reason,
                endpoint_tangent_yaw=path[[0, -1], 2], curvature=curvature,
                curvature_audit=audit, gate_passed_count=gate_count,
                setup_time_ms=setup_ms, query_time_ms=(perf_counter() - started) * 1000)
