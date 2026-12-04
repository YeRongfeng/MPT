"""Build an MPT planning task from a cached legacy Gazebo grid map."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from baselines.common import PlanningTask, occupancy_from_mask
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle
from path_meanflow.physics.stability_map import compute_world_map_yaw_bins, generate_sdf_from_yaw_stability
from path_meanflow.config import DEFAULT_SOURCE_SEED
from path_meanflow.config import MAP_CONFIG, MAP_RESOLUTION, SAFETY_COST_CONFIG


DEFAULT_STAGE2_CHECKPOINT = Path(
    "data/releases/forest_stage2_main.pth"
)


def load_grid_cache(path: Path) -> Dict[str, Any]:
    with np.load(Path(path)) as payload:
        result = {key: np.asarray(payload[key]) for key in payload.files}
    result["metadata"] = json.loads(str(result.pop("metadata_json").item()))
    return result


def _nearest_indices(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.ndim != 1 or source.size < 2 or np.any(np.diff(source) <= 0.0):
        raise ValueError("source grid coordinates must be strictly ascending")
    right = np.searchsorted(source, target)
    right = np.clip(right, 1, source.size - 1)
    left = right - 1
    choose_right = np.abs(source[right] - target) < np.abs(source[left] - target)
    indices = np.where(choose_right, right, left)
    error = np.max(np.abs(source[indices] - target))
    if error > 0.51 * MAP_RESOLUTION:
        raise ValueError(f"target crop is outside the source grid (max error {error})")
    return indices.astype(np.int64)


def load_live_crop(
    grid_cache: Path,
    *,
    crop_center_xy=(0.0, 0.0),
) -> Dict[str, Any]:
    cache = load_grid_cache(grid_cache)
    center_x, center_y = map(float, crop_center_xy)
    target = (
        -MAP_CONFIG.half_extent
        + (np.arange(MAP_CONFIG.grid_size, dtype=np.float64) + 0.5)
        * MAP_RESOLUTION
    )
    target_x = target + center_x
    target_y = target + center_y
    x_indices = _nearest_indices(cache["x"], target_x)
    y_indices = _nearest_indices(cache["y"], target_y)

    def crop(name):
        source = np.asarray(cache[name])
        return source[np.ix_(y_indices, x_indices)].astype(np.float32)

    elevation = crop("elevation")
    normals = np.stack(
        [crop("normal_x"), crop("normal_y"), crop("normal_z")], axis=-1
    )
    obstacle = crop("obstacle_mask")
    normal_norm = np.linalg.norm(normals, axis=-1)
    slope_known = (
        np.isfinite(elevation)
        & np.all(np.isfinite(normals), axis=-1)
        & (normal_norm > 1.0e-6)
    )
    # A measured slope still has a physical normal underneath a marked obstacle.
    # Zero encodes a missing slope for the yaw classifier (no supported heading).
    terrain_normals = np.divide(
        normals, normal_norm[..., None], out=np.zeros_like(normals),
        where=slope_known[..., None],
    )
    measured = slope_known & np.isfinite(obstacle)
    measured_world_normals = np.where(
        measured[..., None],
        terrain_normals,
        np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
    ).astype(np.float32)
    valid = measured & (obstacle <= 0.5)
    normals = np.where(valid[..., None], measured_world_normals,
                       np.array([0, 0, 1], dtype=np.float32))
    mask = erode_mask_for_vehicle(
        valid.astype(np.float32),
        vehicle_radius_meters=SAFETY_COST_CONFIG.vehicle_radius_meters,
        resolution=MAP_RESOLUTION,
    )

    return {
        "elevation": elevation,
        "normals": normals,
        "terrain_normals": terrain_normals,
        "measured_world_normals": measured_world_normals,
        "mask": mask,
        "occupancy": occupancy_from_mask(mask),
        "metadata": {
            "accepted_type": "legacy_gazebo_full_grid_center_crop",
            "crop_center_xy": [center_x, center_y],
            "valid_fraction": float(mask.mean()),
        },
    }


def live_stability_field(layers):
    """Heading stability labels and signed distances from the measured ground, in world axes."""
    nx, ny, nz = np.moveaxis(layers["terrain_normals"], -1, 0)
    labels = compute_world_map_yaw_bins(nx, ny, nz, yaw_bins=MAP_CONFIG.yaw_bins)
    distances = generate_sdf_from_yaw_stability(
        labels, voxel_size_xy=MAP_RESOLUTION, yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight,
    )
    return labels.numpy(), distances.numpy()


def build_live_task(
    grid_cache: Path,
    *,
    start: np.ndarray,
    goal: np.ndarray,
    task_id: int = 0,
    crop_center_xy=(0.0, 0.0),
) -> PlanningTask:
    layers = load_live_crop(grid_cache, crop_center_xy=crop_center_xy)
    center_x, center_y = map(float, crop_center_xy)
    mask = layers["mask"]

    start = np.asarray(start, dtype=np.float32).copy()
    goal = np.asarray(goal, dtype=np.float32).copy()
    start[:2] -= np.asarray([center_x, center_y], dtype=np.float32)
    goal[:2] -= np.asarray([center_x, center_y], dtype=np.float32)
    for label, pose in (("start", start), ("goal", goal)):
        if np.any(np.abs(pose[:2]) >= MAP_CONFIG.half_extent):
            raise ValueError(f"{label} lies outside the 20 m crop: {pose.tolist()}")
        col = int((pose[0] + MAP_CONFIG.half_extent) / MAP_RESOLUTION)
        row = int((pose[1] + MAP_CONFIG.half_extent) / MAP_RESOLUTION)
        if mask[row, col] < 0.5:
            raise ValueError(f"{label} lies in an invalid or obstacle cell: {pose.tolist()}")

    chord = np.linspace(start[:2], goal[:2], 200, dtype=np.float32)
    chord_yaw = np.arctan2(
        goal[1] - start[1], goal[0] - start[0]
    ).astype(np.float32)
    expert_path = np.column_stack(
        [chord, np.full(chord.shape[0], chord_yaw, dtype=np.float32)]
    )
    return PlanningTask(
        environment="legacy_gazebo_map_my_center20m",
        path_id=int(task_id),
        start=start,
        goal=goal,
        expert_path=expert_path,
        elevation=layers["elevation"],
        normals=layers["normals"],
        measured_world_normals=layers["measured_world_normals"],
        mask=mask,
        occupancy=layers["occupancy"],
        cost_map=None,
        mask_metadata=layers["metadata"],
    )


def plan_live_task(
    method: str,
    task: PlanningTask,
    *,
    checkpoint: Path = DEFAULT_STAGE2_CHECKPOINT,
    source_seed: int = DEFAULT_SOURCE_SEED,
    device: str | None = None,
) -> Dict[str, Any]:
    started = time.perf_counter()
    if method == "path_meanflow":
        from baselines.path_meanflow import plan_path_meanflow

        result = plan_path_meanflow(
            task,
            checkpoint=str(checkpoint),
            source_seed=int(source_seed),
            device=device,
        )
    elif method == "uneven_planner":
        from baselines.uneven import plan_uneven

        result = plan_uneven(
            task,
            mask_mode="partial",
            mask_seed=int(source_seed),
            p_mask=1.0,
            shared_map_cache_key="legacy_gazebo_map_my_center20m",
        )
    elif method == "t_hybrid_astar":
        from baselines.t_hybrid import plan_t_hybrid

        result = plan_t_hybrid(task)
    elif method == "neural_astar":
        from baselines.neural_astar import DEFAULT_CHECKPOINT, plan_neural_astar

        result = plan_neural_astar(
            task,
            checkpoint=DEFAULT_CHECKPOINT,
            device=device,
        )
    else:
        raise ValueError(f"unknown method: {method}")
    result = dict(result)
    result["planning_wall_time_s"] = float(time.perf_counter() - started)
    result["method"] = method
    result["task_input"] = task.mask_metadata
    return result


def _serializable_result(result: Dict[str, Any], crop_center_xy) -> Dict[str, Any]:
    serializable = {}
    for key, value in result.items():
        if key == "path" and value is not None:
            path = np.asarray(value, dtype=np.float64).copy()
            path[:, :2] += np.asarray(crop_center_xy, dtype=np.float64)
            serializable[key] = path.tolist()
        elif isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        elif isinstance(value, np.generic):
            serializable[key] = value.item()
        else:
            serializable[key] = value
    return serializable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=("path_meanflow", "uneven_planner", "t_hybrid_astar", "neural_astar"),
    )
    parser.add_argument("--grid-cache", required=True)
    parser.add_argument("--start", type=float, nargs=3, required=True)
    parser.add_argument("--goal", type=float, nargs=3, required=True)
    parser.add_argument("--crop-center", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--source-seed", type=int, default=DEFAULT_SOURCE_SEED)
    parser.add_argument("--checkpoint", default=str(DEFAULT_STAGE2_CHECKPOINT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    task = build_live_task(
        Path(args.grid_cache),
        start=np.asarray(args.start, dtype=np.float32),
        goal=np.asarray(args.goal, dtype=np.float32),
        task_id=args.task_id,
        crop_center_xy=args.crop_center,
    )
    result = plan_live_task(
        args.method,
        task,
        checkpoint=Path(args.checkpoint),
        source_seed=args.source_seed,
        device=args.device,
    )
    payload = {
        "evidence_label": "simulation_planner_preflight_not_formal_evidence",
        "start": list(map(float, args.start)),
        "goal": list(map(float, args.goal)),
        **_serializable_result(result, args.crop_center),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(output)
    print(
        json.dumps(
            {
                key: value
                for key, value in payload.items()
                if key not in {"path", "curvature"}
            },
            indent=2,
        )
    )
    raise SystemExit(0 if payload.get("found") else 2)


if __name__ == "__main__":
    main()
