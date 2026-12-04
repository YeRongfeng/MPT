"""Shared dataset loading and hard-validity evaluation for baseline planners."""

from __future__ import annotations

import json
import pickle
import sys
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

sys.modules.setdefault("numpy._core", np)
if hasattr(np, "core"):
    sys.modules.setdefault("numpy._core._multiarray_umath", np.core._multiarray_umath)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)

from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle, normalize_mask
from path_meanflow.physics.stability_map import STABILITY_MAP_SEMANTIC_VERSION
from path_meanflow.physics.auditor import trajectory_validity_metrics
from path_meanflow.physics.sampling import (
    _interpolate_segment_points, _sample_mask, build_signed_mask_distance_map,
)
from path_meanflow.config import DEFAULT_BASELINE_MASK_SEED
from path_meanflow.config import (  # noqa: E402
    DENSE_TRAJECTORY_POINTS,
    MAP_CONFIG,
    MAP_RESOLUTION,
    SAFETY_COST_CONFIG,
    STABILITY_MAP_FILENAME,
)
from path_meanflow.perception.uav_survey import generate_survey_layers, generate_survey_mask


OBSERVATION_MODES = ("static_partial", "dynamic_partial", "full_observation")


def wrap_angle(yaw: np.ndarray) -> np.ndarray:
    return (np.asarray(yaw, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def world_to_grid(x: float, y: float, *, shape: Tuple[int, int]) -> Tuple[int, int]:
    origin_x, origin_y = MAP_CONFIG.origin_xy
    col = int((float(x) - origin_x) / MAP_RESOLUTION)
    row = int((float(y) - origin_y) / MAP_RESOLUTION)
    row = max(0, min(int(shape[0]) - 1, row))
    col = max(0, min(int(shape[1]) - 1, col))
    return row, col


def grid_to_world(row: int, col: int) -> Tuple[float, float]:
    origin_x, origin_y = MAP_CONFIG.origin_xy
    x = origin_x + (float(col) + 0.5) * MAP_RESOLUTION
    y = origin_y + (float(row) + 0.5) * MAP_RESOLUTION
    return x, y


def resample_xy(path_xy: np.ndarray, num_points: int = DENSE_TRAJECTORY_POINTS) -> np.ndarray:
    points = np.asarray(path_xy, dtype=np.float64)[..., :2]
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError(f"path_xy must be (N,2) with N>=2, got {points.shape}")
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    chord = np.concatenate([[0.0], np.cumsum(segment)])
    if float(chord[-1]) < 1e-6:
        return np.repeat(points[:1], num_points, axis=0).astype(np.float32)
    samples = np.linspace(0.0, chord[-1], int(num_points))
    x = np.interp(samples, chord, points[:, 0])
    y = np.interp(samples, chord, points[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def resample_se2(path: np.ndarray, num_points: int = DENSE_TRAJECTORY_POINTS) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] < 2 or path.shape[0] < 2:
        raise ValueError(f"path must be (N,2|3) with N>=2, got {path.shape}")
    xy = resample_xy(path[:, :2], num_points)
    if path.shape[1] < 3:
        yaw, _ = yaw_and_curvature_from_xy(xy)
        return np.concatenate([xy, yaw[:, None]], axis=1)
    segment = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    chord = np.concatenate([[0.0], np.cumsum(segment)])
    samples = np.linspace(0.0, chord[-1], int(num_points))
    unwrapped = np.unwrap(path[:, 2])
    yaw = np.interp(samples, chord, unwrapped)
    return np.concatenate([xy, wrap_angle(yaw)[:, None]], axis=1).astype(np.float32)


def yaw_and_curvature_from_xy(path_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(path_xy, dtype=np.float64)[..., :2]
    delta = np.gradient(xy, axis=0)
    second = np.gradient(delta, axis=0)
    speed = np.linalg.norm(delta, axis=1)
    yaw = np.arctan2(delta[:, 1], delta[:, 0])
    cross = delta[:, 0] * second[:, 1] - delta[:, 1] * second[:, 0]
    curvature = cross / np.maximum(speed, 1e-6) ** 3
    yaw[0] = yaw[1] if xy.shape[0] > 1 else 0.0
    yaw[-1] = yaw[-2] if xy.shape[0] > 1 else yaw[0]
    return wrap_angle(yaw).astype(np.float32), curvature.astype(np.float32)


def path_length(path_xy: np.ndarray) -> float:
    points = np.asarray(path_xy, dtype=np.float64)[..., :2]
    if points.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


@dataclass
class PlanningTask:
    environment: str
    path_id: int
    start: np.ndarray
    goal: np.ndarray
    expert_path: Optional[np.ndarray]
    elevation: np.ndarray
    normals: np.ndarray
    mask: np.ndarray
    occupancy: np.ndarray
    cost_map: Optional[np.ndarray]
    mask_metadata: Dict[str, Any]
    # Live terrain retains measured slopes at occupied cells for PMF raster
    # interpolation. Dataset tasks already carry the checkpoint's stored channels.
    measured_world_normals: Optional[np.ndarray] = None
    observed_mask: Optional[np.ndarray] = None
    visible_obstacle_mask: Optional[np.ndarray] = None
    visible_free_mask: Optional[np.ndarray] = None
    visible_normals: Optional[np.ndarray] = None
    visible_elevation: Optional[np.ndarray] = None
    physical_center_mask: Optional[np.ndarray] = None

    def planner_view(self) -> PlanningTask:
        if self.observed_mask is None:
            return self
        return replace(self, elevation=self.visible_elevation, normals=self.visible_normals,
                       cost_map=None, physical_center_mask=None, expert_path=None)


@lru_cache(maxsize=4)
def development_endpoints(dataset: Path, split: str):
    """Index saved SE(2) requests without opening demonstration paths."""
    poses = {}
    for manifest in sorted(dataset.glob("experiment_manifest_worker_*.json")):
        for row in json.loads(manifest.read_text())["attempts"]:
            if row["phase"] == split and row["outcome"] == "saved":
                key = (f"env{row['environment_id']:06d}", int(row["path_id"]))
                poses[key] = tuple(np.asarray(row[field], dtype=np.float32)
                                   for field in ("start_pose", "target_pose"))
    return poses


def observe_grid(elevation, normals, valid, pcseg, start, goal, *, mode, seed,
                 p_mask=1.0, bounds=MAP_CONFIG.bounds, resolution=MAP_RESOLUTION):
    """Build world-frame sensor layers shared by all canonical observation modes."""
    if mode not in OBSERVATION_MODES:
        raise ValueError(f"Unknown observation mode {mode}")
    if mode == "full_observation":
        observed = np.ones(elevation.shape, dtype=bool)
        obstacle = pcseg.copy()
        meta = {"accepted_type": "full_map", "extra_obstacle_count": 0}
    else:
        observed, obstacle, meta = generate_survey_layers(
            elevation.shape, seed=seed, elevation=elevation,
            base_obstacle_mask=pcseg, start_pose=start, goal_pose=goal,
            bounds=bounds, resolution=resolution, p_mask=p_mask,
            require_trajectory_clear=False,
            extra_obstacles="corridor_dynamic" if mode == "dynamic_partial" else "none",
        )
        # Survey endpoint protection reserves scan coverage and dynamic placement.
        # Actual segmented returns still occupy their measured cells.
        obstacle = observed & (obstacle | pcseg)
    free = observed & valid & ~obstacle
    return (observed, obstacle, free, np.where(observed[..., None] & valid[..., None], normals, 0),
            np.where(observed & valid, elevation, np.nan), meta)


def load_environment(
    env_dir: Path,
    *,
    stability_map_root: Optional[Path] = None,
) -> Dict[str, Any]:
    env_dir = Path(env_dir)
    with open(env_dir / "map.p", "rb") as handle:
        env = pickle.load(handle)
    tensor = np.asarray(env["tensor"], dtype=np.float32)
    stability_file = env_dir / STABILITY_MAP_FILENAME
    if stability_map_root is not None:
        cached = Path(stability_map_root) / f"{env_dir.name}.npz"
        if cached.is_file():
            stability_file = cached
    cost_map = None
    if stability_file.is_file():
        with np.load(stability_file) as stability:
            if ("semantic_version" not in stability or
                    str(stability["semantic_version"].item()) != STABILITY_MAP_SEMANTIC_VERSION):
                raise ValueError(f"{stability_file}: rebuild evaluation field with the heading stability criterion")
            cost_map = np.asarray(stability["cost_map"], dtype=np.float32)
    return {
        "environment": env_dir.name,
        "tensor": tensor,
        "elevation": tensor[:, :, 0],
        "normals": tensor[:, :, 1:4],
        "map_mask": (
            normalize_mask(env["mask"], tensor.shape[:2], source=f"{env_dir}/map.p['mask']")
            if "mask" in env
            else None
        ),
        "cost_map": cost_map,
        "obstacle_mask": env.get("obstacle_mask"),
        "valid_mask": env.get("valid_mask"),
        "bounds": tuple(env.get("bounds", MAP_CONFIG.bounds)),
        "resolution": float(env.get("resolution", MAP_RESOLUTION)),
    }


def load_expert_path(env_dir: Path, path_id: int) -> np.ndarray:
    with open(Path(env_dir) / f"path_{int(path_id)}.p", "rb") as handle:
        payload = pickle.load(handle)
    return np.asarray(payload["path"], dtype=np.float32)


def build_task_mask(
    elevation: np.ndarray,
    expert_xy: np.ndarray,
    *,
    mask_mode: str,
    path_id: int,
    mask_seed: int,
    p_mask: float,
    map_mask: Optional[np.ndarray] = None,
    obstacle_mask: Optional[np.ndarray] = None,
    bounds: Tuple[float, float, float, float] = MAP_CONFIG.bounds,
    resolution: float = MAP_RESOLUTION,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    source_mask = (
        np.ones(elevation.shape, dtype=np.float32)
        if map_mask is None
        else normalize_mask(map_mask, elevation.shape, source="map mask")
    )
    if mask_mode == "full":
        if obstacle_mask is not None:
            source_mask = source_mask * (np.asarray(obstacle_mask) <= .5)
        mask = erode_mask_for_vehicle(
            source_mask,
            vehicle_radius_meters=SAFETY_COST_CONFIG.vehicle_radius_meters,
            resolution=resolution,
        )
        return mask, {"accepted_type": "full_map", "masked_fraction": 0.0}
    uav_mask, metadata = generate_survey_mask(
        elevation.shape,
        expert_xy,
        int(mask_seed) + int(path_id) * 1_000_003,
        bounds=bounds,
        resolution=resolution,
        p_mask=float(p_mask),
        elevation=elevation, start_pose=expert_xy[0], goal_pose=expert_xy[-1],
        base_obstacle_mask=obstacle_mask,
        vehicle_radius_m=SAFETY_COST_CONFIG.vehicle_radius_meters,
        require_trajectory_clear=(mask_mode != "stage2_independent"),
        return_metadata=True,
    )
    mask = erode_mask_for_vehicle(
        source_mask * uav_mask,
        vehicle_radius_meters=SAFETY_COST_CONFIG.vehicle_radius_meters,
        resolution=resolution,
    )
    metadata = dict(metadata)
    metadata["source"] = "uav_survey"
    metadata["source_mask_fraction"] = float(source_mask.mean())
    metadata["final_mask_fraction"] = float(mask.mean())
    return mask, metadata


def occupancy_from_mask(mask: np.ndarray) -> np.ndarray:
    """True where the vehicle center cannot go. Unknown/forbidden are obstacles."""
    return np.asarray(mask, dtype=np.float32) < 0.5


def make_task(
    env_dir: Path,
    path_id: int,
    *,
    mask_mode: str = "partial",
    mask_seed: int = DEFAULT_BASELINE_MASK_SEED,
    p_mask: float = 1.0,
    stability_map_root: Optional[Path] = None,
    endpoint_poses: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> PlanningTask:
    env = load_environment(env_dir, stability_map_root=stability_map_root)
    if mask_mode in OBSERVATION_MODES:
        if endpoint_poses is None:
            endpoint_poses = development_endpoints(env_dir.parent.parent, env_dir.parent.name).get(
                (env_dir.name, int(path_id))
            )
        if endpoint_poses is None:
            raise ValueError(f"{env_dir.name}/path_{path_id} needs an SE(2) task manifest entry")
        start, goal = np.asarray(endpoint_poses, dtype=np.float32)
        elevation, normals = env["elevation"], env["normals"]
        valid = np.isfinite(elevation) & np.isfinite(normals).all(axis=-1)
        if env["valid_mask"] is not None:
            valid &= np.asarray(env["valid_mask"]) > 0.5
        if env["map_mask"] is not None:
            valid &= env["map_mask"] > 0.5
        pcseg = (np.zeros_like(valid) if env["obstacle_mask"] is None
                 else np.asarray(env["obstacle_mask"]) > 0.5)
        seed = int(mask_seed) + int(path_id) * 1_000_003
        observed, obstacle, free, visible_normals, visible_elevation, metadata = observe_grid(
            elevation, normals, valid, pcseg, start, goal, mode=mask_mode, seed=seed,
            p_mask=p_mask, bounds=env["bounds"], resolution=env["resolution"],
        )
        erosion = dict(vehicle_radius_meters=SAFETY_COST_CONFIG.vehicle_radius_meters,
                       resolution=env["resolution"])
        mask = erode_mask_for_vehicle(free, **erosion)
        physical = erode_mask_for_vehicle(valid & ~(pcseg | obstacle), **erosion)
        metadata.update(mode=mask_mode, mask_seed=int(mask_seed), survey_seed=seed,
                        observed_fraction=float(observed.mean()))
        return PlanningTask(
            env["environment"], int(path_id), start, goal, None, visible_elevation,
            visible_normals, mask, occupancy_from_mask(mask), env["cost_map"], metadata,
            observed_mask=observed, visible_obstacle_mask=obstacle, visible_free_mask=free,
            visible_normals=visible_normals, visible_elevation=visible_elevation,
            physical_center_mask=physical,
        )
    expert = load_expert_path(env_dir, path_id)
    mask, metadata = build_task_mask(
        env["elevation"],
        expert,
        mask_mode=mask_mode,
        path_id=path_id,
        mask_seed=mask_seed,
        p_mask=p_mask,
        map_mask=env["map_mask"],
        obstacle_mask=env["obstacle_mask"],
        bounds=env["bounds"],
        resolution=env["resolution"],
    )
    return PlanningTask(
        environment=env["environment"],
        path_id=int(path_id),
        start=expert[0].astype(np.float32),
        goal=expert[-1].astype(np.float32),
        expert_path=expert,
        elevation=env["elevation"],
        normals=env["normals"],
        mask=mask,
        occupancy=occupancy_from_mask(mask),
        cost_map=env["cost_map"],
        mask_metadata=metadata,
    )


def evaluate_xy_path(
    path_xy: np.ndarray,
    task: PlanningTask,
    *,
    yaw: Optional[np.ndarray] = None,
    curvature: Optional[np.ndarray] = None,
    curvature_audit: Optional[np.ndarray] = None,
    endpoint_tangent_yaw: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Score a forward sampled path; use the independent task poses at both ends.

    With XY/SE2 samples only, tangents are measured from the first and last
    moving segments, and curvature is an estimate. Planners with native curve
    derivatives can supply their exact endpoint tangents in world coordinates.
    """
    if task.cost_map is None:
        raise FileNotFoundError(
            f"stability_map.npz missing for {task.environment}; cannot run hard validity"
        )
    path = np.asarray(path_xy, dtype=np.float64)
    native_grid = curvature_audit is not None and len(path) == DENSE_TRAJECTORY_POINTS
    dense_se2 = path if native_grid else resample_se2(path)
    dense = dense_se2[:, :2]
    segments = np.diff(path[:, :2], axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    moving = segments[lengths > 0.0]
    if endpoint_tangent_yaw is None:
        endpoint_tangents = np.full(2, np.nan)
        if len(moving):
            first_last = moving[[0, -1]]
            endpoint_tangents = np.arctan2(first_last[:, 1], first_last[:, 0])
    else:
        endpoint_tangents = np.asarray(endpoint_tangent_yaw, dtype=np.float64)
        if endpoint_tangents.shape != (2,):
            raise ValueError("endpoint_tangent_yaw must contain the start and goal tangent yaw")
    chord = np.r_[0., lengths.cumsum()]
    sampling = np.linspace(0., chord[-1], len(dense))
    if yaw is None:
        yaw = dense_se2[:, 2].copy()
        yaw[[0, -1]] = path[[0, -1], 2] if path.shape[1] >= 3 else endpoint_tangents
    else:
        yaw = np.asarray(yaw)
        if yaw.shape == (len(path),):
            aligned = wrap_angle(np.interp(sampling, chord, np.unwrap(yaw)))
            aligned[[0, -1]] = yaw[[0, -1]]
            yaw = aligned
        elif yaw.shape != (len(dense),):
            raise ValueError("yaw must align with path samples or the dense evaluation grid")
    native_curvature = None
    if curvature is None:
        _, curvature = yaw_and_curvature_from_xy(dense)
    else:
        native_curvature = np.asarray(curvature)
        if native_curvature.shape == (len(path),) and not native_grid:
            curvature = np.interp(sampling, chord, np.abs(native_curvature))
        elif native_curvature.shape != (len(dense),):
            raise ValueError("curvature must align with path samples or the dense evaluation grid")
    physical_center_mask = getattr(task, "physical_center_mask", None)
    if curvature_audit is None:
        curvature_audit_values = native_curvature
        if curvature_audit_values is None:
            curvature_audit_values = curvature if physical_center_mask is None else (
                yaw_and_curvature_from_xy(resample_xy(path, 1001))[1]
            )
    else:
        curvature_audit_values = curvature_audit
    torch_device = torch.device(device)
    validity = trajectory_validity_metrics(
        torch.as_tensor(dense, dtype=torch.float32, device=torch_device)[None],
        torch.as_tensor(task.cost_map, dtype=torch.float32, device=torch_device),
        MAP_CONFIG.cost_map_info(),
        analytic_yaw=torch.as_tensor(yaw, dtype=torch.float32, device=torch_device)[None],
        analytic_curvature=torch.as_tensor(
            curvature, dtype=torch.float32, device=torch_device
        )[None],
        analytic_curvature_audit=torch.as_tensor(
            curvature_audit_values, dtype=torch.float32, device=torch_device,
        )[None],
        endpoint_tangent_yaw=torch.as_tensor(
            endpoint_tangents, dtype=torch.float32, device=torch_device
        )[None],
        d_safe=SAFETY_COST_CONFIG.hard_stability_margin_meters,
        mask=torch.as_tensor(task.mask, dtype=torch.float32, device=torch_device),
        start_pose=torch.as_tensor(task.start, dtype=torch.float32, device=torch_device)[None],
        goal_pose=torch.as_tensor(task.goal, dtype=torch.float32, device=torch_device)[None],
        condition_ids=torch.zeros(1, dtype=torch.long, device=torch_device),
    )
    scalar = {}
    for key, value in validity.items():
        tensor = torch.as_tensor(value)
        if tensor.ndim == 0:
            scalar[key] = tensor.item()
        elif tensor.numel() == 1:
            scalar[key] = tensor.reshape(-1)[0].item()
        elif tensor.ndim == 1 and tensor.numel() <= 4:
            scalar[key] = [float(item) for item in tensor.detach().cpu()]
    scalar["path_length_m"] = path_length(dense)
    scalar["chord_length_m"] = float(np.linalg.norm(task.goal[:2] - task.start[:2]))
    scalar["curvature_source"] = (
        "analytic_1001" if curvature_audit is not None else
        "sampled_xy_estimate" if native_curvature is None else "provided_samples"
    )
    if physical_center_mask is not None:
        points = torch.as_tensor(dense, dtype=torch.float32, device=torch_device)[None]
        # A 200-point path plus the two interior thirds of each segment gives
        # 598 collision samples. Long segments also get the auditor's spacing.
        thirds = points[:, :-1, None] + (points[:, 1:, None] - points[:, :-1, None]) * (
            torch.arange(1, 3, device=torch_device)[None, None, :, None] / 3
        )
        map_info = MAP_CONFIG.cost_map_info()
        samples = torch.cat([points, thirds.flatten(1, 2),
                             _interpolate_segment_points(points, spacing_m=MAP_RESOLUTION / 2)], dim=1)

        def clearance_ok(mask):
            signed = build_signed_mask_distance_map(mask, map_info, device=torch_device)
            return bool((_sample_mask(samples, signed, map_info, mode="nearest") >=
                         -SAFETY_COST_CONFIG.hard_constraint_epsilon).all().item())

        scalar["clear_ok"] = bool(scalar["box_ok"] and clearance_ok(physical_center_mask))
        scalar["forb_ok"] = bool(scalar["forbidden_region_ok"] and clearance_ok(task.mask))
        scalar["stab_ok"] = bool(scalar["stability_ok"])
        scalar["stab_margin_015_ok"] = scalar["min_stability_margin"] > 0.15
        scalar["yaw_ok"] = bool(scalar["endpoint_yaw_ok"] and scalar["endpoint_position_ok"])
        scalar["peak_curvature"] = scalar["max_curvature"]
        continuous_tangent = True
        if native_curvature is None and curvature_audit is None:
            # The sampled peak is useful descriptively. A true corner in a
            # returned polyline has a tangent jump regardless of sample phase.
            heading = np.arctan2(moving[:, 1], moving[:, 0])
            continuous_tangent = bool(len(heading) and np.all(np.abs(wrap_angle(np.diff(heading))) <= 1e-5))
        epsilon = SAFETY_COST_CONFIG.hard_constraint_epsilon
        scalar["curv_1p6_ok"] = bool(continuous_tangent and scalar["peak_curvature"] <= 1.6 + epsilon)
        scalar["curv_2p1_ok"] = bool(continuous_tangent and scalar["peak_curvature"] <= 2.1 + epsilon)
        base_valid = all(scalar[key] for key in ("finite_ok", "clear_ok", "forb_ok", "stab_ok", "yaw_ok"))
        for label in ("1p6", "2p1"):
            scalar[f"strict_{label}_ok"] = bool(base_valid and scalar[f"curv_{label}_ok"])
        scalar["strict_valid"] = scalar["strict_1p6_ok"]
    return scalar


def infeasible_result(reason: str) -> Dict[str, Any]:
    return {
        "strict_valid": False,
        "forbidden_region_ok": False,
        "stability_ok": False,
        "curvature_ok": False,
        "endpoint_yaw_ok": False,
        "endpoint_position_ok": False,
        "failure_reason": reason,
        "path_length_m": None,
        "peak_curvature": None,
        **dict.fromkeys(("clear_ok", "forb_ok", "stab_ok", "stab_margin_015_ok", "yaw_ok",
                         "curv_1p6_ok", "curv_2p1_ok", "strict_1p6_ok", "strict_2p1_ok"), False),
    }


def summarize_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    planned = [item for item in records if item.get("found", False)]
    n = max(1, len(records))

    def _rate(key: str) -> float:
        values = [bool(item.get(key, False)) for item in records]
        return float(sum(values) / n)

    lengths = [
        float(item["path_length_m"])
        for item in planned
        if item.get("strict_valid") and item.get("path_length_m") is not None
    ]
    times = [float(item["planning_time_s"]) for item in records if "planning_time_s" in item]
    found_times = [
        float(item["planning_time_s"])
        for item in records
        if item.get("found") and "planning_time_s" in item
    ]
    times_sorted = sorted(times)
    p95 = times_sorted[int(0.95 * (len(times_sorted) - 1))] if times_sorted else None
    end_to_end_times = [
        float(item["end_to_end_time_s"])
        for item in records
        if "end_to_end_time_s" in item
    ]
    map_setup_times = [
        float(item["map_setup_time_s"])
        for item in records
        if "map_setup_time_s" in item
    ]
    means = {}
    for key in ("path_length_m", "peak_curvature", "setup_time_ms", "query_time_ms"):
        values = [float(item[key]) for item in records if item.get(key) is not None]
        means[f"mean_{key}"] = float(np.mean(values)) if values else None
    return {
        "count": len(records),
        "found_count": len(planned),
        "found_rate": float(len(planned) / n),
        "strict_1p6_given_found": (
            sum(bool(item.get("strict_1p6_ok")) for item in planned) / len(planned) if planned else None
        ),
        **{f"{key}_rate": _rate(key) for key in (
            "clear_ok", "forb_ok", "stab_ok", "stab_margin_015_ok", "yaw_ok",
            "curv_1p6_ok", "curv_2p1_ok", "strict_1p6_ok", "strict_2p1_ok",
        )},
        **means,
        "joint_pass_count": sum(bool(item.get("strict_valid")) for item in planned),
        "feasible_at_1": _rate("strict_valid"),
        "pass_given_found": {
            key: (sum(bool(item[key]) for item in planned) / len(planned)
                  if planned and all(key in item for item in planned) else None)
            for key in ("forbidden_region_ok", "stability_ok", "curvature_ok",
                        "endpoint_position_ok", "endpoint_yaw_ok", "strict_valid")
        },
        "forbidden_pass": _rate("forbidden_region_ok"),
        "stability_pass": _rate("stability_ok"),
        "curvature_pass": _rate("curvature_ok"),
        "yaw_pass": _rate("endpoint_yaw_ok"),
        "mean_feasible_length_m": float(np.mean(lengths)) if lengths else None,
        "mean_planning_time_s": float(np.mean(times)) if times else None,
        "p95_planning_time_s": p95,
        "mean_planning_time_found_s": (
            float(np.mean(found_times)) if found_times else None
        ),
        "mean_end_to_end_time_s": (
            float(np.mean(end_to_end_times)) if end_to_end_times else None
        ),
        "mean_map_setup_time_s": (
            float(np.mean(map_setup_times)) if map_setup_times else None
        ),
    }


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, float(time.perf_counter() - start)
