"""Interactive inference and per-waypoint readouts from the frozen forest evaluators."""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import pickle
import threading
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, label
import torch

from dataLoader_dit import STABILITY_MAP_SEMANTIC_VERSION
from deployment.inference import CANONICALIZATION_SEMANTICS, load_inference_model
from deployment.visible_gate import _select, _support_margin, sample_batch_candidates, score_visible_candidates
from geometry.canonicalization import canonicalize_map, canonicalize_pose, canonicalize_trajectory, decanonicalize_trajectory
from grad_optimizer import (
    _box_signed_distance_at_xy, _interpolate_segment_points, _safe_map_bounds,
    _sample_cost_map_at_xy_yaw, _sample_mask, build_signed_mask_distance_map,
    trajectory_validity_metrics,
)
from map_config import CANONICAL_MAP_CONFIG as GRID, MAP_CONFIG as WORLD, SAFETY_COST_CONFIG as SAFETY
from map_config import STABILITY_MAP_FILENAME
from path_inputs import MASK_NOISE_SEED_OFFSET, MASK_NOISE_STD, build_masked_normal_input
from path_inputs import erode_mask_for_vehicle, forest_checkpoint_normals
from posterior_pipeline import _direct_cost_source_distribution_metrics, normalize_poses
from uav_mask import _grid_centers, _v3_cells, generate_uav_v3_observation_layers

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/forest_hab_15_9_9p1_yaw_v5_pcseg_20261201"
SPLITS = ("val", "train")
S2 = "path_meanflow_forest_yaw_v5_pcseg_uav_v3_s2_20261201"
MODELS = {
    "v3b_s2_u10000": ("二阶段主模型 pcseg+UAV-v3b（u=10,000）",
                       "path_meanflow_forest_yaw_v5_pcseg_uav_v3b_s2_20261202/stage2_update_010000.pth"),
    "v3b_s2_u15000": ("二阶段里程碑 pcseg+UAV-v3b（u=15,000）",
                       "path_meanflow_forest_yaw_v5_pcseg_uav_v3b_s2_20261202/stage2_update_015000.pth"),
    "v3b_s2_u12500": ("二阶段里程碑 pcseg+UAV-v3b（u=12,500）",
                       "path_meanflow_forest_yaw_v5_pcseg_uav_v3b_s2_20261202/stage2_update_012500.pth"),
    "v3b_s2_u7500": ("二阶段里程碑 pcseg+UAV-v3b（u=7,500）",
                      "path_meanflow_forest_yaw_v5_pcseg_uav_v3b_s2_20261202/stage2_update_007500.pth"),
    "v3b_s1_ep20": ("一阶段先验 pcseg+UAV-v3b（第 20 轮）",
                     "path_meanflow_forest_yaw_v5_pcseg_uav_v3b_s1_20261202/stage1_epoch_020.pth"),
    "new_s2_u11700": ("上代主模型 pcseg+UAV-v3 二阶段（u=11,700）",
                       f"{S2}/stage2_peak_strict.pth"),
    "new_s2_u12500": ("上代里程碑 pcseg+UAV-v3 二阶段（u=12,500）",
                       f"{S2}/stage2_update_012500.pth"),
    "new_s2_u9100": ("上代原生最佳 pcseg+UAV-v3 二阶段（u=9,100）",
                      f"{S2}/stage2_best.pth"),
    "new_s1_ep20": ("上代一阶段先验 pcseg+UAV-v3（第 20 轮）",
                     "path_meanflow_forest_yaw_v5_pcseg_uav_v3_s1_20261201/stage1_epoch_020.pth"),
    "old_s2_u7200": ("旧版基线 Clean 二阶段（UAV-v1，u=7,200）",
                      "path_meanflow_forest_yaw_v5_clean_s2_20261130/stage2_best.pth"),
}
MODES = ("full", "uav_v3_static", "uav_v3_dynamic")
WORLD_INFO, GRID_INFO = WORLD.cost_map_info(), GRID.cost_map_info()
SAFE_BOX = _safe_map_bounds(WORLD_INFO, SAFETY.boundary_safe_pixels)
EPS = SAFETY.hard_constraint_epsilon
WORLD_X, WORLD_Y = _grid_centers(WORLD.map_shape, WORLD.bounds, WORLD.resolution)
CURVATURE_LIMITS = (1.6, 2.1)


class InputError(ValueError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


def number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise InputError(f"{name} 必须是 {low} 到 {high} 的整数")
    return value


def pose(value, name):
    try:
        point = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        raise InputError(f"{name} 需要有限数值 [x,y,yaw]") from None
    if point.shape != (3,) or not np.isfinite(point).all():
        raise InputError(f"{name} 需要有限数值 [x,y,yaw]")
    return point


def raster(value, name, default=False):
    if value is None:
        return np.full(WORLD.map_shape, default, dtype=bool)
    try:
        if isinstance(value, dict):
            if value.get("encoding") != "u8-base64":
                raise ValueError("unknown raster encoding")
            value = np.frombuffer(base64.b64decode(value["data"], validate=True), dtype=np.uint8)
            value = value.reshape(WORLD.map_shape)
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError, KeyError, OverflowError):
        raise InputError(f"{name} 需要 100×100 的 0/1 数组") from None
    if arr.shape != WORLD.map_shape or not np.isin(arr, [0, 1]).all():
        raise InputError(f"{name} 需要 100×100 的 0/1 数组")
    return arr > .5


def obstacles(value):
    if isinstance(value, list) and value and isinstance(value[0], dict):
        result = raster(None, "extra_obstacles")
        for entry in value:
            if not isinstance(entry, dict):
                raise InputError("圆形画笔需要 x、y、radius")
            point = pose([entry.get("x"), entry.get("y"), entry.get("radius")], "画笔")
            if not 0 < point[2] <= WORLD.size_meters:
                raise InputError("画笔半径超出范围")
            result |= np.hypot(WORLD_X - point[0], WORLD_Y - point[1]) <= point[2]
        return result
    return raster(None if isinstance(value, list) and not value else value, "extra_obstacles")


def encoded(values, *, byte=False, limits=False):
    image = np.asarray(values, dtype=np.uint8 if byte else "<f4")
    result = {
        "encoding": "u8-base64" if byte else "f32le-base64",
        "shape": list(image.shape),
        "data": base64.b64encode(image.tobytes()).decode("ascii"),
    }
    if limits:
        result.update(min=float(image.min()), max=float(image.max()))
    return result


def eroded(free):
    return erode_mask_for_vehicle(free) > .5


def inside_box(x, y):
    x0, x1, y0, y1 = SAFE_BOX
    return (x >= x0 - EPS) & (x <= x1 + EPS) & (y >= y0 - EPS) & (y <= y1 + EPS)


def world_cell(point):
    xy = np.clip(np.asarray(point[:2], dtype=np.float64), -WORLD.half_extent, WORLD.half_extent)
    col, row = np.floor((xy + WORLD.half_extent) / WORLD.resolution).astype(int).clip(0, WORLD.grid_size - 1)
    return row, col


def read_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


@dataclass
class Scene:
    elevation: np.ndarray
    world_normals: np.ndarray
    slope: np.ndarray
    valid: np.ndarray
    pcseg: np.ndarray
    world_free: np.ndarray
    stability: np.ndarray
    tasks: list

    @property
    def best(self):
        return self.stability.max(axis=-1)

    def payload(self):
        normals = self.world_normals
        unit = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
        light = np.array([-.45, .45, .77])
        hillshade = np.clip(.23 + .77 * (unit @ light), 0, 1)
        worst = self.stability.min(axis=-1)
        risk = np.interp(worst, [-.15, 0, .15, .45], [1, .66, .33, 0])
        proximity = np.exp(-distance_transform_edt(self.world_free) * WORLD.resolution / .65)
        combined = np.where(self.world_free,
                            .48 * risk + .32 * proximity + .20 * np.clip(self.slope / 45, 0, 1), 1)
        layers = {
            "elevation": encoded(self.elevation, limits=True),
            "hillshade": encoded(hillshade),
            "slope_deg": encoded(self.slope, limits=True),
            "normals_rgb": encoded(np.rint(np.clip(unit * .5 + .5, 0, 1) * 255), byte=True),
            "stability_worst_margin": encoded(worst, limits=True),
            "stability_best_margin": encoded(self.best, limits=True),
            "stability_risk": encoded(risk),
            "pcseg_obstacle": encoded(self.pcseg, byte=True),
            "pcseg_eroded_forbidden": encoded(~eroded(~self.pcseg), byte=True),
            "valid_terrain": encoded(self.valid, byte=True),
            "combined_cost": encoded(combined),
        }
        return dict(bounds=WORLD.bounds, resolution=WORLD.resolution, shape=WORLD.map_shape,
                    layers=layers, dataset_tasks=self.tasks,
                    statistics=dict(pcseg_fraction=float(self.pcseg.mean()),
                                    forbidden_fraction=float((~self.world_free).mean()),
                                    unstable_some_yaw_fraction=float((worst <= 0).mean())))


@dataclass
class Observation:
    values: np.ndarray
    canonical_mask: np.ndarray
    canonical_visible_free: np.ndarray
    canonical_auto_free: np.ndarray
    canonical_extra_free: np.ndarray
    canonical_pcseg_free: np.ndarray
    world_observed: np.ndarray
    base_observed_world: np.ndarray
    auto_extra_world: np.ndarray
    manual_extra: np.ndarray
    effective_world: np.ndarray
    metadata: dict


def project_to_world(values, start, goal):
    centers = torch.from_numpy(np.stack((WORLD_X, WORLD_Y), axis=-1))
    local = canonicalize_trajectory(centers, start, goal)
    grid = (local / GRID.half_extent)[None]
    values = torch.as_tensor(values, dtype=torch.float32)[None]
    return torch.nn.functional.grid_sample(
        values, grid, mode="nearest", padding_mode="zeros", align_corners=False,
    )[0].numpy() > .5


def observation_for(scene, start, goal, data):
    mode = data.get("mode", "full")
    if mode not in MODES:
        raise InputError("观测模式无效")
    seed = number(data.get("mask_seed", 20260821), "mask_seed", 0, 2**53 - 1)
    given = data.get("uav_observation")
    manual_blind = raster(data.get("manual_blind"), "manual_blind")
    manual_extra = obstacles(data.get("extra_obstacles"))
    native = given is None and mode != "full"

    def canonical(values, *, normals=None, method="nearest"):
        return canonicalize_map(
            torch.from_numpy(np.asarray(values, dtype=np.float32)), start, goal,
            source_bounds=WORLD.bounds, output_bounds=GRID.bounds, output_size=GRID.map_shape,
            normal_channels=normals, mode=method,
        )

    values = np.concatenate((scene.elevation[None],
                             forest_checkpoint_normals(scene.world_normals).transpose(2, 0, 1)))
    mapped = canonical(values, normals=(1, 2, 3), method="bilinear")
    values = mapped.values.numpy()
    support = mapped.valid_mask[0].numpy() > .999
    usable = canonical(np.stack((scene.valid, scene.pcseg, manual_blind, manual_extra))).values.numpy() > .5
    valid, pcseg, blind, extra = usable
    support &= valid
    if native:
        local_start, local_goal = [canonicalize_pose(p, start, goal).numpy() for p in (start, goal)]
        observed, detected, meta = generate_uav_v3_observation_layers(
            GRID.map_shape, seed=seed, elevation=values[0], base_obstacle_mask=pcseg,
            bounds=GRID.bounds, resolution=GRID.resolution, require_trajectory_clear=False,
            enable_extra_obstacles=mode == "uav_v3_dynamic",
            start_pose=local_start, goal_pose=local_goal, configuration_support=support,
            endpoint_corridor_m=SAFETY.endpoint_mask_corridor_meters,
            vehicle_radius_m=SAFETY.vehicle_radius_meters,
        )
        auto = detected & ~pcseg
        world_observed, world_auto = project_to_world(np.stack((observed, auto)), start, goal)
    else:
        world_observed = raster(given, "uav_observation", default=True)
        world_auto = np.zeros(WORLD.map_shape, dtype=bool)
        observed = canonical(world_observed[None]).values[0].numpy() > .5
        detected, auto = pcseg, np.zeros(GRID.map_shape, dtype=bool)
        meta = dict(accepted_type="complete" if given is None else "custom",
                    used_fallback=False, extra_obstacle_count=0)

    mask = support & eroded(observed & ~(detected | blind | extra))
    visible = support & eroded(observed & ~blind)
    base_observed = world_observed
    world_observed = world_observed & ~manual_blind
    world_mask = project_to_world(mask[None], start, goal)[0]
    meta.update(mode=mode, mask_seed=seed, world_observed_fraction=float(world_observed.mean()),
                input_fraction=float(mask.mean()))
    return Observation(values, mask, visible, eroded(~auto), eroded(~(auto | extra)),
                       eroded(~(detected & pcseg)), world_observed, base_observed, world_auto,
                       manual_extra, world_mask, meta)


def endpoint_problem(scene, obs, start, goal, point):
    row, col = world_cell(point)
    if not inside_box(*point[:2]):
        return "越出车体安全边界"
    if not scene.world_free[row, col]:
        return "落在点云障碍的膨胀禁行区或无效地表"
    if obs is None:
        return None
    if not eroded(~obs.manual_extra)[row, col]:
        return "落在新增障碍的膨胀禁行区"
    local = canonicalize_pose(point, start, goal)[:2]
    xy = local.view(1, 1, 2)
    if _sample_mask(xy, obs.canonical_mask, GRID_INFO, mode="nearest").item() > .5:
        return None
    if _sample_mask(xy, obs.canonical_extra_free, GRID_INFO, mode="nearest").item() <= .5:
        return "落在新增障碍的膨胀禁行区"
    if _sample_mask(xy, obs.canonical_pcseg_free, GRID_INFO, mode="nearest").item() <= .5:
        return "落在点云障碍的模型输入禁行区"
    return "落在未观测区或其安全边缘"


def pose_suggestions(scene, obs, endpoints, issues, data):
    authored_free = eroded(
        raster(data.get("uav_observation"), "uav_observation", default=True)
        & ~raster(data.get("manual_blind"), "manual_blind")
        & ~obstacles(data.get("extra_obstacles")),
    )
    allowed = scene.world_free & inside_box(WORLD_X, WORLD_Y) & authored_free
    if obs is not None:
        allowed &= obs.effective_world
    xs, ys = WORLD_X[allowed], WORLD_Y[allowed]
    suggestions = {f"snapped_{key}": None for key in issues}
    if not xs.size:
        return suggestions

    choices = {key: np.argsort(np.hypot(xs - endpoints[key][0].item(), ys - endpoints[key][1].item()))
               for key in issues}
    offsets = dict.fromkeys(issues, 0)
    # A proposed snap changes the task frame. Recheck the nearest candidates
    # in their new frame so the browser can submit the suggested pose directly.
    for _ in range(24):
        attempt = endpoints.copy()
        for key, offset in offsets.items():
            if offset >= len(choices[key]):
                return suggestions
            idx = choices[key][offset]
            attempt[key] = torch.tensor([round(float(xs[idx]), 4), round(float(ys[idx]), 4),
                                         endpoints[key][2].item()], dtype=torch.float32)
        start, goal = attempt["start"], attempt["goal"]
        if torch.linalg.vector_norm(start[:2] - goal[:2]) <= 1e-6:
            offsets[next(iter(offsets))] += 1
            continue
        checked = observation_for(scene, start, goal, data)
        blocked = [key for key, point in attempt.items() if endpoint_problem(scene, checked, start, goal, point)]
        if not blocked:
            return {f"snapped_{key}": attempt[key].tolist() for key in issues}
        shift = set(blocked).intersection(issues) or issues
        for key in shift:
            offsets[key] += 1
    return suggestions


def check_endpoints(scene, obs, start, goal, data):
    endpoints = {"start": start, "goal": goal}
    issues = {key: problem for key, point in endpoints.items()
              if (problem := endpoint_problem(scene, obs, start, goal, point))}
    if issues:
        suggestions = pose_suggestions(scene, obs, endpoints, issues, data)
        message = "，".join(("起点" if key == "start" else "终点") + issue for key, issue in issues.items())
        raise InputError(message, endpoint_errors=issues, **suggestions)


def random_poses(scene, supplied, seed, prefer_hard):
    free = scene.world_free & supplied & (scene.best > 0) & inside_box(WORLD_X, WORLD_Y)
    components, _ = label(free)
    cells = np.argwhere(components > 0)
    if len(cells) < 2:
        raise InputError("当前观测与手绘图层没有足够的连通可行格")
    rng = np.random.default_rng(seed)
    yaws = WORLD.cost_map_origin[2] + np.arange(WORLD.yaw_bins) * (2 * np.pi / WORLD.yaw_bins)
    world_allowed = scene.world_free & supplied
    offsets = np.linspace(0, SAFETY.endpoint_mask_corridor_meters, 6)

    def facing(cell, xy, chord_yaw, sign):
        angular = np.abs(np.angle(np.exp(1j * (yaws - chord_yaw))))
        for i in np.argsort(angular):
            if scene.stability[cell[0], cell[1], i] <= 0:
                continue
            yaw = yaws[i]
            line = xy + offsets[:, None] * [np.cos(yaw) * sign, np.sin(yaw) * sign]
            pixels, within = _v3_cells(line, WORLD.map_shape, WORLD.bounds, WORLD.resolution)
            if within and world_allowed[pixels].all() and inside_box(*line[-1]):
                return [round(float(xy[0]), 4), round(float(xy[1]), 4), float(yaw)]
        return None

    fallback = None
    # Try random starts first, then every remaining start if there is no admissible pair.
    chosen = rng.permutation(len(cells))
    for n, index in enumerate(chosen):
        if fallback and n >= 240:
            return fallback
        first = cells[index]
        delta = (cells - first) * WORLD.resolution
        d = np.hypot(*delta.T)
        options = np.flatnonzero((components[tuple(cells.T)] == components[tuple(first)]) &
                                 (d >= 4 - EPS) & (d <= 14 + EPS))
        for end_index in rng.permutation(options):
            last = cells[end_index]
            start_xy = np.array([WORLD_X[tuple(first)], WORLD_Y[tuple(first)]])
            goal_xy = np.array([WORLD_X[tuple(last)], WORLD_Y[tuple(last)]])
            angle = math.atan2(*(goal_xy - start_xy)[::-1])
            start, goal = facing(first, start_xy, angle, 1), facing(last, goal_xy, angle, -1)
            if start is None or goal is None:
                continue
            chord = np.linspace(start_xy, goal_xy, 1 + int(np.ceil(d[end_index] / .05)))
            pixels, _ = _v3_cells(chord, WORLD.map_shape, WORLD.bounds, WORLD.resolution)
            margin = _sample_cost_map_at_xy_yaw(
                chord[None], np.full((1, len(chord)), angle), scene.stability, WORLD_INFO, "cpu",
            ).amin().item()
            blocked = not bool(scene.world_free[pixels].all())
            hard = blocked or margin <= 0
            reasons = (["直线穿过真实点云禁行区"] if blocked else []) + (["直行姿态的稳定裕量 ≤ 0 m"] if margin <= 0 else [])
            result = dict(start=start, goal=goal, distance_m=float(d[end_index]), connected=True,
                          hard=hard, hard_reasons=reasons, chord_min_margin_m=margin)
            if not prefer_hard or hard:
                return result
            fallback = fallback or result
            # Spread hard trials across starting cells.
            break
    if fallback:
        return fallback
    raise InputError("当前连通区内找不到间距 4–14 m 且朝向可行的起终点")


def crossed_cells_ok(points, free, grid):
    pixels, within = _v3_cells(points, free.shape, grid.bounds, grid.resolution)
    return bool(within and free[pixels].all())


def traversed_segments(points, free, grid):
    """Localize crossings using the same cell traversal as the frozen evaluator."""
    if crossed_cells_ok(points, free, grid):
        return np.ones(len(points) - 1, dtype=bool)
    indices = np.floor((points - [grid.bounds[0], grid.bounds[2]]) / grid.resolution).astype(int)
    inside = ((indices >= 0) & (indices < grid.grid_size)).all(axis=-1)
    cols, rows = indices.clip(0, grid.grid_size - 1).T
    good = inside & free[rows, cols]
    same = (indices[1:] == indices[:-1]).all(axis=-1)
    segments = good[:-1] & good[1:]
    for i in np.flatnonzero(segments & ~same):
        segments[i] = crossed_cells_ok(points[i:i+2], free, grid)
    return segments


def mark_segments(points, segments):
    points[:-1] |= segments
    points[1:] |= segments


def diagnostics(flags, xy, arc, curvature, true_margin, slope, limit):
    labels = {
        1: "撞入 3D 点云树林禁行区",
        2: "撞入突发或手绘障碍禁行区",
        4: "进入 UAV 未观测区或越界",
        8: "地形侧翻风险",
        16: "解析曲率超限",
    }
    priority = (1, 2, 8, 4, 16)
    spans = []
    edges = np.flatnonzero(np.diff(np.pad((flags != 0).astype(np.int8), 1)))
    for first, end in edges.reshape(-1, 2):
        combined = int(np.bitwise_or.reduce(flags[first:end]))
        reasons = []
        for bit in priority:
            subset = np.flatnonzero(flags[first:end] & bit) + first
            if not len(subset):
                continue
            peak = int(subset[len(subset)//2])
            reason = dict(flag=bit, label=labels[bit], peak_idx=peak)
            if bit == 8:
                peak = int(subset[true_margin[subset].argmin()])
                reason.update(value=float(true_margin[peak]), unit="m", threshold=0,
                              slope_deg=float(slope[peak]),
                              summary=f"地形侧翻风险 · 裕量 {true_margin[peak]:.3f} m · 坡度 {slope[peak]:.1f}°")
            elif bit == 16:
                peak = int(subset[curvature[subset].argmax()])
                reason.update(value=float(curvature[peak]), unit="m⁻¹", threshold=limit,
                              summary=f"解析曲率超限 · |κ| {curvature[peak]:.3f} > {limit:.1f} m⁻¹")
            else:
                reason["summary"] = labels[bit]
            reason.update(peak_idx=peak, s=float(arc[peak]), xy=xy[peak].tolist())
            reasons.append(reason)
        main = reasons[0]
        spans.append(dict(start_idx=int(first), end_idx=int(end-1), s0=float(arc[first]), s1=float(arc[end-1]),
                          flags=combined, peak_idx=main["peak_idx"], xy=main["xy"], main_flag=main["flag"],
                          reason=main["summary"], reasons=reasons))
    return sorted(spans, key=lambda span: (priority.index(span["main_flag"]), span["start_idx"]))


def projected_curvature(audit, count):
    # Both spline grids are uniform in the same parameter t. Bin around each
    # displayed waypoint in t so even a peak between two waypoints is retained.
    bins = np.rint(np.linspace(0, count - 1, audit.shape[1])).astype(int)
    projected = np.zeros((len(audit), count), dtype=np.float32)
    np.maximum.at(projected, (np.arange(len(audit))[:, None], bins), np.abs(audit))
    return projected


def point_margin_visible(image, geometry):
    xy, yaw = geometry["position"], geometry["yaw"]
    cell = (xy + GRID.half_extent) / GRID.resolution - .5
    samples = torch.nn.functional.grid_sample(
        image, (2 * (cell / (GRID.grid_size - 1)) - 1)[None],
        mode="nearest", padding_mode="border", align_corners=True,
    )[0]
    visible = (samples[3] > .5) & ((xy >= -GRID.half_extent) & (xy < GRID.half_extent)).all(-1)
    normals = torch.where(visible[..., None], samples[:3].permute(1, 2, 0), 0.)
    return _support_margin(normals, yaw).masked_fill(~visible, torch.nan)


def hard_audit(scene, obs, geometry, physical, audit, image, start, goal, limit):
    # Perform the complete physical audit on the resident tensors. Keep the
    # original canonical geometry for the observation check, as in protocol.score.
    device = physical.device
    xy, yaw, local = physical[..., :2], physical[..., 2], geometry["position"]
    field = torch.as_tensor(scene.stability, device=device)
    allowed = obs.canonical_mask
    signed = build_signed_mask_distance_map(allowed, GRID_INFO, device=device)
    verdict = trajectory_validity_metrics(
        xy, field, WORLD_INFO, analytic_yaw=yaw, analytic_curvature=geometry["curvature"],
        analytic_curvature_audit=audit, mask=allowed, signed_mask_distance_map=signed,
        mask_trajectory=local, mask_map_info=GRID_INFO,
        start_pose=start[None], goal_pose=goal[None], d_safe=0., curvature_limit=limit,
        start_yaw_tolerance_rad=.35, goal_yaw_tolerance_rad=.35,
    )
    margin = _sample_cost_map_at_xy_yaw(xy, yaw, field, WORLD_INFO, device)
    visible_margin = point_margin_visible(image, geometry)
    world_interior = _interpolate_segment_points(xy, spacing_m=.5 * WORLD.resolution)
    canonical_interior = _interpolate_segment_points(local, spacing_m=.5 * GRID.resolution)
    box_bad = _box_signed_distance_at_xy(xy, WORLD_INFO, SAFETY.boundary_safe_pixels) < -EPS
    mask_bad = _sample_mask(local, signed, GRID_INFO, mode="nearest") < -EPS
    if world_interior.shape[1]:
        box_interiors = _box_signed_distance_at_xy(world_interior, WORLD_INFO, SAFETY.boundary_safe_pixels) < -EPS
        box_bad[:, :-1] |= box_interiors.reshape(len(xy), xy.shape[1]-1, -1).any(-1)
    if canonical_interior.shape[1]:
        mask_interiors = _sample_mask(canonical_interior, signed, GRID_INFO, mode="nearest") < -EPS
        mask_bad[:, :-1] |= mask_interiors.reshape(len(xy), xy.shape[1]-1, -1).any(-1)
    elevation = _sample_mask(xy, scene.elevation, WORLD_INFO)
    slope = _sample_mask(xy, scene.slope, WORLD_INFO)
    arc = torch.nn.functional.pad(xy.diff(dim=1).norm(dim=-1).cumsum(dim=1), (1, 0))
    if not torch.isfinite(physical).all() or not torch.isfinite(audit).all():
        raise ValueError("模型返回非有限轨迹或解析曲率")
    xy, yaw, local, margin, visible_margin, box_bad, mask_bad, elevation, slope, arc, audit = [
        value.cpu().numpy() for value in
        (xy, yaw, local, margin, visible_margin, box_bad, mask_bad, elevation, slope, arc, audit)]
    verdict = {key: verdict[key].cpu().tolist() for key in (
        "finite_ok", "endpoint_position_ok", "endpoint_yaw_ok", "stability_ok",
        "curvature_ok", "forbidden_region_ok", "max_curvature", "min_stability_margin",
        "start_yaw_error", "goal_yaw_error")}
    curvature = projected_curvature(audit, xy.shape[1])
    manual_free = eroded(~obs.manual_extra)
    check_manual = bool(obs.manual_extra.any())
    check_auto = not bool(obs.canonical_auto_free.all())
    for i, path in enumerate(xy):
        pcseg_ok = crossed_cells_ok(path, scene.world_free, WORLD)
        world_extra_ok = crossed_cells_ok(path, manual_free, WORLD) if check_manual else True
        auto_extra_ok = crossed_cells_ok(local[i], obs.canonical_auto_free, GRID) if check_auto else True
        input_segments = traversed_segments(local[i], allowed, GRID)
        input_bad = mask_bad[i].copy()
        mark_segments(input_bad, ~input_segments)
        pcseg_bad = np.zeros(len(path), dtype=bool)
        extra_bad = pcseg_bad.copy()
        # A crop exit is tagged independently, even if every edge cell is free.
        clipped = np.clip(path, -WORLD.half_extent + 4*EPS, WORLD.half_extent - 4*EPS)
        if not pcseg_ok:
            mark_segments(pcseg_bad, ~traversed_segments(clipped, scene.world_free, WORLD))
        if not world_extra_ok:
            mark_segments(extra_bad, ~traversed_segments(clipped, manual_free, WORLD))
        if input_bad.any() or not auto_extra_ok:
            local_clipped = np.clip(local[i], -GRID.half_extent + 4*EPS, GRID.half_extent - 4*EPS)
            mark_segments(pcseg_bad, ~traversed_segments(local_clipped, obs.canonical_pcseg_free, GRID))
            mark_segments(extra_bad, ~traversed_segments(local_clipped, obs.canonical_extra_free, GRID))
        blind = box_bad[i].copy()
        mark_segments(blind, ~traversed_segments(local[i], obs.canonical_visible_free, GRID))
        blind |= input_bad & ~(pcseg_bad | extra_bad)
        flags = (pcseg_bad.astype(np.uint8) | (extra_bad.astype(np.uint8) << 1) |
                 (blind.astype(np.uint8) << 2) | ((margin[i] <= 0).astype(np.uint8) << 3) |
                 ((curvature[i] - np.float32(limit) > EPS).astype(np.uint8) << 4))
        true_visible_ok = verdict["forbidden_region_ok"][i] and bool(input_segments.all())
        extra_ok = world_extra_ok and auto_extra_ok
        forbidden = true_visible_ok and pcseg_ok and extra_ok
        finite = verdict["finite_ok"][i]
        stable = verdict["stability_ok"][i] and finite
        endpoints = verdict["endpoint_position_ok"][i] and verdict["endpoint_yaw_ok"][i]
        peak = verdict["max_curvature"][i]
        joint = forbidden and stable and endpoints
        spans = diagnostics(flags, path, arc[i], curvature[i], margin[i], slope[i], limit)
        yield dict(
            xy=path.tolist(), yaw=yaw[i].tolist(), arc_s=arc[i].tolist(), length_m=float(arc[i, -1]),
            curvature=curvature[i].tolist(), true_stability_margin=margin[i].tolist(),
            vis_stability_margin=[float(v) if np.isfinite(v) else None for v in visible_margin[i]],
            elevation=elevation[i].tolist(), slope_deg=slope[i].tolist(), status_flags=flags.tolist(),
            unsafe_segments=spans, risk_idx=spans[0]["peak_idx"] if spans else int(margin[i].argmin()),
            true_joint_ok=bool(joint and verdict["curvature_ok"][i]),
            true_joint_ok_1p6=bool(joint and np.float32(peak)-np.float32(1.6) <= EPS),
            true_joint_ok_2p1=bool(joint and np.float32(peak)-np.float32(2.1) <= EPS),
            true_forbidden_ok=bool(forbidden), true_pcseg_ok=bool(pcseg_ok), true_extra_obs_ok=bool(extra_ok),
            true_visible_ok=bool(true_visible_ok), true_stability_ok=bool(stable),
            true_curvature_ok=verdict["curvature_ok"][i] and finite,
            true_endpoint_ok=endpoints, peak_curvature=peak,
            min_stability_margin_m=verdict["min_stability_margin"][i],
            start_yaw_error_rad=verdict["start_yaw_error"][i], goal_yaw_error_rad=verdict["goal_yaw_error"][i],
        )


def sort_gate(scores):
    remaining = torch.arange(len(scores["gate_all_ok"]), device=scores["gate_all_ok"].device)
    order = []
    # The official choice function also defines the full displayed ranking.
    for _ in range(len(remaining)):
        index, _ = _select({name: values[remaining] for name, values in scores.items()})
        order.append(remaining[index])
        remaining = remaining[torch.arange(len(remaining), device=index.device) != index]
    return torch.stack(order).tolist()


class Engine:
    def __init__(self, device):
        self.device = torch.device(device)
        self.paths = {key: ROOT / "data" / filename for key, (_, filename) in MODELS.items()
                      if (ROOT / "data" / filename).is_file()}
        if not self.paths:
            raise RuntimeError("未找到已注册模型权重")
        self.default_model = next(iter(self.paths))
        # Build the allowlist without ever enumerating the dataset's parent.
        self.scenes = {
            split: {f"env{i:06d}": DATA / split / f"env{i:06d}" for i in range(100)
                    if (DATA / split / f"env{i:06d}" / "map.p").is_file()}
            for split in SPLITS
        }
        self.pool = OrderedDict()
        self.lock = threading.RLock()
        self._scene = lru_cache(maxsize=8)(self._read_scene)

    def catalog(self):
        return dict(default_model_id=self.default_model,
                    models=[dict(id=key, label=MODELS[key][0], checkpoint=MODELS[key][1])
                            for key in self.paths],
                    splits={split: list(paths) for split, paths in self.scenes.items()})

    def health(self):
        cuda = self.device.type == "cuda"
        memory = {}
        if cuda:
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(index)
            memory = dict(allocated_mib=torch.cuda.memory_allocated(self.device) / 2**20,
                          reserved_mib=torch.cuda.memory_reserved(self.device) / 2**20,
                          device_used_mib=(total - free) / 2**20, total_mib=total / 2**20)
        return dict(status="ok", device=str(self.device),
                    gpu_name=torch.cuda.get_device_name(self.device) if cuda else None,
                    loaded_models=list(self.pool.copy()), memory=memory)

    def scene(self, split, env):
        if not isinstance(split, str) or split not in self.scenes:
            raise InputError("场景分区只能是 val 或 train")
        if not isinstance(env, str) or env not in self.scenes[split]:
            raise InputError("未知场景")
        return self._scene(split, env)

    def _read_scene(self, split, env):
        expected = DATA / split / env
        # Validate each actual asset before opening it, even through a symlink.
        def asset(name):
            path = expected / name
            if path.resolve() != path:
                raise InputError("场景资产须位于白名单目录内")
            return path

        raw = read_pickle(asset("map.p"))
        elevation = np.asarray(raw["tensor"][..., 0], dtype=np.float32)
        # map.p already stores checkpoint-native signed XY. Decode for display
        # and use the same conversion as deployment when building model inputs.
        world_normals = forest_checkpoint_normals(raw["tensor"][..., 1:4])
        slope = np.degrees(np.arctan2(np.linalg.norm(world_normals[..., :2], axis=-1),
                                      np.abs(world_normals[..., 2])))
        valid, pcseg = np.asarray(raw["valid_mask"], bool), np.asarray(raw["obstacle_mask"], bool)
        with np.load(asset(STABILITY_MAP_FILENAME), allow_pickle=False) as cache:
            if (cache["semantic_version"].item() != STABILITY_MAP_SEMANTIC_VERSION or
                    not np.array_equal(cache["map_bounds"], WORLD.bounds)):
                raise ValueError(f"{env} 的 yaw-v5 缓存与物理栅格不匹配")
            stability = np.asarray(cache["cost_map"], np.float32)
        tasks = []
        for i in range(10):
            reference = np.asarray(read_pickle(asset(f"path_{i}.p"))["path"], np.float32)
            start, goal = np.asarray(raw["task_endpoints"][i], np.float32)
            tasks.append(dict(id=i, start=start.tolist(), goal=goal.tolist(),
                              expert=reference[np.linspace(0, len(reference) - 1, min(len(reference), 100),
                                                          dtype=int)].tolist()))
        return Scene(elevation, world_normals, slope, valid, pcseg, eroded(valid & ~pcseg), stability, tasks)

    def model_id(self, value):
        if not isinstance(value, str) or value not in self.paths:
            raise InputError("所选模型权重不可用")
        return value

    def _load(self, key):
        if key not in self.pool:
            if len(self.pool) == 2:
                self.pool.popitem(last=False)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            model, checkpoint = load_inference_model(self.paths[key], "cpu")
            if checkpoint.get("canonicalization_semantics") != CANONICALIZATION_SEMANTICS:
                raise ValueError("所选模型与正式任务坐标系不兼容")
            noise_std = float(checkpoint.get("mask_noise_std", MASK_NOISE_STD))
            del checkpoint
            self.pool[key] = (model.to(self.device), noise_std)
        self.pool.move_to_end(key)
        return self.pool[key]

    def activate(self, data):
        primary = self.model_id(data.get("model_id", self.default_model))
        compare = data.get("compare_model_id")
        with self.lock:
            self._load(primary)
            if compare is not None:
                self._load(self.model_id(compare))
            return self.health()

    def warmup(self):
        with self.lock:
            self._load(self.default_model)
        env = next(iter(self.scenes["val"]))
        scene = self.scene("val", env)
        pair = random_poses(scene, np.ones(WORLD.map_shape, dtype=bool), 20260831, False)
        self.generate(dict(split="val", env=env, start=pair["start"], goal=pair["goal"], k=16))

    def uav_mask(self, data):
        scene = self.scene(data.get("split"), data.get("env"))
        start, goal = self._poses(data)
        if not bool(inside_box(*start[:2]) and inside_box(*goal[:2])):
            check_endpoints(scene, None, start, goal, data)
        obs = observation_for(scene, start, goal, data)
        return dict(uav_observation=encoded(obs.world_observed, byte=True),
                    base_uav_observation=encoded(obs.base_observed_world, byte=True),
                    auto_extra_obstacles=encoded(obs.auto_extra_world, byte=True),
                    effective_input_mask=encoded(obs.effective_world, byte=True), metadata=obs.metadata,
                    endpoint_errors={key: msg for key, point in (("start", start), ("goal", goal))
                                     if (msg := endpoint_problem(scene, obs, start, goal, point))})

    def random_pose(self, data):
        scene = self.scene(data.get("split"), data.get("env"))
        supplied = raster(data.get("effective_free_mask"), "effective_free_mask", default=True)
        seed = number(data.get("seed", time.time_ns() % 2**32), "seed", 0, 2**53-1)
        prefer_hard = data.get("prefer_hard") is True
        if "mode" not in data and "extra_obstacles" not in data and "manual_blind" not in data:
            return random_poses(scene, supplied, seed, prefer_hard)
        # Random pose changes the task frame and a native UAV scan can move with
        # it. Confirm the candidate against the observation it will actually use.
        for offset in range(12):
            result = random_poses(scene, supplied, seed + offset, prefer_hard)
            start, goal = self._poses(result)
            obs = observation_for(scene, start, goal, data)
            if any(endpoint_problem(scene, obs, start, goal, point) for point in (start, goal)):
                continue
            components, _ = label(obs.canonical_mask)
            local = canonicalize_trajectory(torch.stack((start, goal)), start, goal).numpy()
            cols, rows = np.floor((local[:, :2] + GRID.half_extent) / GRID.resolution).astype(int).T
            first, second = components[rows, cols]
            if first and first == second:
                return result
        raise InputError("重建观测后未找到配置空间连通的起终点，请重摇航线或调整手绘区域")

    @staticmethod
    def _poses(data):
        start, goal = (torch.from_numpy(pose(data.get(name), name)) for name in ("start", "goal"))
        if torch.linalg.vector_norm(start[:2] - goal[:2]) <= 1e-6:
            raise InputError("起点和终点必须分开")
        return start, goal

    @torch.inference_mode()
    def generate(self, data):
        scene = self.scene(data.get("split"), data.get("env"))
        key = self.model_id(data.get("model_id", self.default_model))
        other = data.get("compare_model_id")
        if other is not None:
            other = self.model_id(other)
            if other == key:
                raise InputError("对照模型须与主模型不同")
        k = number(data.get("k", 16), "K", 1, 32)
        limit = data.get("curvature_limit", 1.6)
        if limit not in CURVATURE_LIMITS:
            raise InputError("曲率阈值须为 1.6 或 2.1 m⁻¹")
        seed = number(data.get("source_seed", 20260831), "source_seed", 0, 2**53-1)
        default_mask_seed = seed if data.get("mode", "full") == "full" else 20260821
        mask_seed = number(data.get("mask_seed", default_mask_seed), "mask_seed", 0, 2**53-1)
        start, goal = self._poses(data)
        if not bool(inside_box(*start[:2]) and inside_box(*goal[:2])):
            check_endpoints(scene, None, start, goal, data)
        obs = observation_for(scene, start, goal, data)
        check_endpoints(scene, obs, start, goal, data)
        with self.lock:
            main = self._generate(key, scene, obs, start, goal, k, limit, seed, mask_seed)
            compare = self._generate(other, scene, obs, start, goal, k, limit, seed, mask_seed) if other else None
        return dict(main=main, compare=compare, k=k, curvature_limit=limit, source_seed=seed,
                    observation_metadata=obs.metadata, effective_input_mask=encoded(obs.effective_world, byte=True),
                    canonical_input_mask=encoded(obs.canonical_mask, byte=True), canonical_bounds=GRID.bounds)

    def _generate(self, key, scene, obs, start, goal, k, limit, seed, mask_seed):
        model, std = self._load(key)
        device = self.device
        normals = obs.values[1:4].transpose(1, 2, 0)
        prepared = build_masked_normal_input(normals, obs.canonical_mask, mask_seed + MASK_NOISE_SEED_OFFSET,
                                             noise_std=std)
        poses = [canonicalize_pose(p, start, goal) for p in (start, goal)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        began = time.perf_counter()
        image = torch.from_numpy(prepared.transpose(2, 0, 1)).contiguous()[None].to(device)
        a, b = normalize_poses(*poses, model.coordinate_scale, device)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # Task 11 draws all 16 even for K=1. A second such block keeps the
        # first 16 draws unchanged when expanding the slider to K=32.
        blocks = [torch.randn(16, model.num_edges, 2, generator=generator)]
        if k > 16:
            blocks.append(torch.randn(16, model.num_edges, 2, generator=generator))
        noise = torch.cat(blocks)[:k].to(device)
        geometry, audit = sample_batch_candidates(model, image, a, b, noise)
        scores = score_visible_candidates(image, geometry, audit, curvature_limit=limit)
        selection, passed = _select(scores)
        physical = decanonicalize_trajectory(
            torch.cat((geometry["position"], geometry["yaw"][..., None]), dim=-1),
            start.to(device), goal.to(device))
        physical_cpu = physical.cpu()
        selected, released = int(selection), bool(passed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - began) * 1000
        # Rank on CPU after transferring the small score table in one stack.
        names = list(scores)
        score_table = torch.stack([scores[name].float() for name in names]).cpu()
        rank_scores = dict(zip(names, score_table))
        rank_scores["gate_all_ok"] = rank_scores["gate_all_ok"].bool()
        order = sort_gate(rank_scores)
        rows = list(hard_audit(scene, obs, geometry, physical, audit, image, start.to(device), goal.to(device), limit))
        for i, row in enumerate(rows):
            row.update(index=i, gate_all_ok=bool(rank_scores["gate_all_ok"][i]), gate_selected=i == selected,
                       gate_min_stability_margin_m=float(rank_scores["vis_min_stability"][i]),
                       gate_mask_violation_count=int(rank_scores["mask_violation_count"][i]))
        diversity = _direct_cost_source_distribution_metrics(physical_cpu[..., :2][None])
        return dict(model_id=key, selected_index=selected, gate_passed=released, gate_order=order,
                    gate_passed_count=int(rank_scores["gate_all_ok"].sum()),
                    oracle_passed_count=sum(row["true_joint_ok"] for row in rows),
                    pairwise_distance_m=diversity["pairwise_path_distance_m"], latency_ms=elapsed, candidates=rows)
