"""Differentiable forbidden-region, stability, and curvature cost."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from path_meanflow.config import SAFETY_COST_CONFIG
from .derivatives import (
    discrete_turning_curvature,
    stable_analytic_curvature_violation,
    stable_analytic_yaw,
    top_tail_mean,
)
from .sampling import (
    _poses_for_batch,
    _box_signed_distance_at_xy,
    _interpolate_segment_points,
    _safe_map_bounds,
    _sample_cost_map_on_dense_trajectory,
    _sample_mask,
    build_signed_mask_distance_map,
)


def differentiable_safety_cost(
    trajectory,
    start_pose,
    goal_pose,
    stability_cost_map,
    map_info,
    *,
    analytic_yaw=None,
    analytic_curvature=None,
    analytic_first_derivative=None,
    analytic_second_derivative=None,
    curvature_derivatives=None,
    mask=None,
    signed_mask_distance_map=None,
    mask_trajectory=None,
    mask_map_info=None,
    return_per_sample=False,
    return_components=False,
    stability_tail_ratio=SAFETY_COST_CONFIG.tail_ratio,
    curvature_tail_ratio=SAFETY_COST_CONFIG.curvature_tail_ratio,
    forbidden_tail_ratio=SAFETY_COST_CONFIG.forbidden_tail_ratio,
    d_safe=SAFETY_COST_CONFIG.d_safe_meters,
    alpha=SAFETY_COST_CONFIG.softplus_alpha,
    curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
    curvature_safe_limit=None,
    curvature_softplus_beta=None,
    boundary_safe_pixels=SAFETY_COST_CONFIG.boundary_safe_pixels,
    forbidden_weight=SAFETY_COST_CONFIG.forbidden_weight,
    stability_weight=SAFETY_COST_CONFIG.obstacle_weight,
    curvature_weight=SAFETY_COST_CONFIG.curvature_weight,
    endpoint_yaw_weight=0.0,
    regularization_weight=SAFETY_COST_CONFIG.quality_weight,
    short_segment_weight=SAFETY_COST_CONFIG.short_segment_weight,
):
    """Stage 2 独立特权 cost，不在内部调用旧的总 cost 函数。

    主目标只有统一禁区、稳定性和解析曲率；端点 yaw 是表示不变量，
    只保留 assertion/诊断，不再进入 Stage 2 cost。proposal tether 在外层
    优化器中加入。
    """
    trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
    if trajectory.ndim == 2:
        trajectory = trajectory.unsqueeze(0)
    if trajectory.ndim != 3 or trajectory.shape[-1] < 2:
        raise ValueError(
            "trajectory 必须为 (N,2/3) 或 (B,N,2/3)，"
            f"实际为 {tuple(trajectory.shape)}"
        )
    if trajectory.shape[1] < 4:
        raise ValueError("特权 cost 至少需要 4 个稠密轨迹点")
    traj_xy = trajectory[..., :2]
    mask_xy = traj_xy if mask_trajectory is None else torch.as_tensor(
        mask_trajectory, dtype=traj_xy.dtype, device=traj_xy.device
    )[..., :2]
    if mask_xy.ndim == 2:
        mask_xy = mask_xy.unsqueeze(0)
    if mask_xy.shape != traj_xy.shape:
        raise ValueError(
            "mask_trajectory must have the same (B,N,2) shape as trajectory"
        )
    device = traj_xy.device
    batch_size, num_points, _ = traj_xy.shape
    mask_map_info = map_info if mask_map_info is None else mask_map_info

    ratios = {
        "stability_tail_ratio": stability_tail_ratio,
        "curvature_tail_ratio": curvature_tail_ratio,
        "forbidden_tail_ratio": forbidden_tail_ratio,
    }
    for name, ratio in ratios.items():
        if not 0.0 < float(ratio) <= 1.0:
            raise ValueError(f"{name} 必须位于 (0,1]")
    if alpha <= 0.0 or d_safe <= 0.0 or curvature_limit <= 0.0:
        raise ValueError("alpha、d_safe 和 curvature_limit 必须为正数")
    weights = {
        "forbidden_weight": forbidden_weight,
        "stability_weight": stability_weight,
        "curvature_weight": curvature_weight,
        "endpoint_yaw_weight": endpoint_yaw_weight,
        "regularization_weight": regularization_weight,
        "short_segment_weight": short_segment_weight,
    }
    for name, weight in weights.items():
        if float(weight) < 0.0:
            raise ValueError(f"{name} 不能为负数")

    derivatives_provided = (
        analytic_first_derivative is not None,
        analytic_second_derivative is not None,
    )
    if derivatives_provided[0] != derivatives_provided[1]:
        raise ValueError(
            "analytic_first_derivative and analytic_second_derivative "
            "must be provided together"
        )
    if derivatives_provided[0]:
        yaw_for_cost, yaw_backward_scale = stable_analytic_yaw(
            analytic_first_derivative,
            minimum_segment_meters=(
                SAFETY_COST_CONFIG.curvature_min_segment_meters
            ),
            num_trajectory_points=num_points,
        )
    else:
        yaw_for_cost = analytic_yaw
        yaw_backward_scale = torch.full(
            traj_xy.shape[:2],
            float("nan"),
            dtype=traj_xy.dtype,
            device=device,
        )

    x, y, yaw, stability = _sample_cost_map_on_dense_trajectory(
        traj_xy,
        yaw_for_cost,
        stability_cost_map,
        map_info,
        device,
    )
    resolution = float(map_info["resolution"])

    # 训练软代价使用正裕度 d_safe；硬验收单独要求路径的最小稳定性场值 > 0。
    stability_point_violation = (
        F.softplus(alpha * (d_safe - stability)) / (alpha * d_safe)
    )
    stability_cost = top_tail_mean(
        stability_point_violation,
        stability_tail_ratio,
    )

    if analytic_curvature is None:
        raise ValueError(
            "Production geometry requires analytic_curvature from B-spline "
            "p'(t), p''(t); finite-difference curvature is not accepted."
        )
    curvature = torch.as_tensor(
        analytic_curvature, dtype=traj_xy.dtype, device=device
    )
    if curvature.shape != traj_xy.shape[:2]:
        raise ValueError(
            f"analytic_curvature must be {tuple(traj_xy.shape[:2])}, got "
            f"{tuple(curvature.shape)}"
        )
    safe_limit = curvature_limit if curvature_safe_limit is None else curvature_safe_limit
    if curvature_derivatives is not None or derivatives_provided[0]:
        first, second = (analytic_first_derivative, analytic_second_derivative)
        if curvature_derivatives is not None:
            first, second = curvature_derivatives
        raw_turning_violation, analytic_speed = (
            stable_analytic_curvature_violation(
                first,
                second,
                curvature_limit=safe_limit,
                minimum_segment_meters=(
                    SAFETY_COST_CONFIG.curvature_min_segment_meters
                ),
                num_trajectory_points=num_points if curvature_derivatives is None else first.shape[1],
                softplus_beta=curvature_softplus_beta,
            )
        )
    else:
        # Compatibility path for diagnostics that only carry precomputed
        # curvature. Production Stage 2 forwards always provide derivatives.
        signed_ratio = curvature / float(safe_limit) - 1.0
        raw_turning_violation = (F.relu(signed_ratio) if curvature_softplus_beta is None else
                                 F.softplus(curvature_softplus_beta * signed_ratio) / curvature_softplus_beta)
        analytic_speed = torch.full_like(curvature, float("nan"))
    # Near the hard boundary log1p(v) ~= v, while severe cusp-like outliers
    # receive a robust, unbounded penalty whose derivative cannot dominate an
    # entire model update solely because of their distance from the boundary.
    turning_violation = torch.log1p(raw_turning_violation)
    segment_length = torch.linalg.vector_norm(
        traj_xy[:, 1:] - traj_xy[:, :-1],
        dim=-1,
    )
    minimum_segment = float(
        SAFETY_COST_CONFIG.curvature_min_segment_meters
    )
    short_segment_violation = F.relu(
        minimum_segment - segment_length
    ) / max(resolution, 1e-9)
    short_segment_point_violation = torch.empty_like(curvature)
    short_segment_point_violation[:, 0] = short_segment_violation[:, 0]
    short_segment_point_violation[:, -1] = short_segment_violation[:, -1]
    short_segment_point_violation[:, 1:-1] = torch.maximum(
        short_segment_violation[:, :-1],
        short_segment_violation[:, 1:],
    )
    short_segment_penalty = float(short_segment_weight) * short_segment_point_violation
    if curvature_derivatives is None:
        curvature_point_violation = turning_violation + short_segment_penalty
        curvature_cost = top_tail_mean(curvature_point_violation, curvature_tail_ratio)
    else:
        speed_floor = minimum_segment * (analytic_speed.shape[1] - 1)
        low_speed_penalty = float(short_segment_weight) * F.relu(1.0 - analytic_speed / speed_floor)
        curvature_point_violation = turning_violation + low_speed_penalty
        curvature_cost = (top_tail_mean(curvature_point_violation, curvature_tail_ratio)
                          + top_tail_mean(short_segment_penalty, curvature_tail_ratio))

    width, height, _ = map_info["size"]
    x_min, x_max, y_min, y_max = _safe_map_bounds(
        map_info,
        boundary_safe_pixels,
    )
    box_signed_distance = torch.stack(
        [
            x - x_min,
            x_max - x,
            y - y_min,
            y_max - y,
        ],
        dim=-1,
    ).amin(dim=-1)
    # Evaluate every original point and every interior segment sample.  The
    # latter is required for both the external mask and the physical box:
    # checking only the 200 stored points can miss a forbidden crossing.
    segment_points = _interpolate_segment_points(
        traj_xy,
        spacing_m=0.5 * resolution,
    )
    segment_box_signed_distance = _box_signed_distance_at_xy(
        segment_points,
        map_info,
        boundary_safe_pixels,
    )
    box_constraint_signed_distance = torch.cat(
        [box_signed_distance, segment_box_signed_distance],
        dim=1,
    )
    box_violation_meters = F.relu(-box_constraint_signed_distance)
    # 完整地图时 mask 距离为足够大的正常数，因此统一距离自然退化为 box。
    mask_signed_distance = torch.full_like(
        x,
        resolution * math.hypot(width, height),
    )
    mask_segment_signed_distance = torch.empty(
        (batch_size, 0),
        dtype=traj_xy.dtype,
        device=device,
    )
    if mask is not None:
        if signed_mask_distance_map is None:
            signed_mask_distance_map = build_signed_mask_distance_map(
                mask,
                mask_map_info,
                device=device,
            )
        mask_signed_distance = _sample_mask(
            mask_xy,
            signed_mask_distance_map,
            mask_map_info,
        )
        if segment_points.shape[1] > 0:
            mask_segment_points = _interpolate_segment_points(
                mask_xy,
                spacing_m=0.5 * float(mask_map_info["resolution"]),
            )
            mask_segment_signed_distance = _sample_mask(
                mask_segment_points,
                signed_mask_distance_map,
                mask_map_info,
                mode="bilinear",
            )
    segment_composite_clearance = (
        segment_box_signed_distance
        if mask is None
        else torch.minimum(
            mask_segment_signed_distance,
            segment_box_signed_distance,
        )
    )
    # 这是 mask clearance 与 box clearance 的复合安全裕度；其符号严格正确，
    # 但在两类边界交汇处不声称是交集边界的精确欧氏 signed distance。
    composite_clearance = torch.minimum(
        mask_signed_distance,
        box_signed_distance,
    )
    composite_clearance_forbidden = torch.cat(
        [composite_clearance, segment_composite_clearance],
        dim=1,
    )
    mask_signed_distance_for_metrics = torch.cat(
        [mask_signed_distance, mask_segment_signed_distance],
        dim=1,
    )
    forbidden_point_violation = F.softplus(
        -alpha * composite_clearance_forbidden / resolution
    ) / alpha
    forbidden_cost = top_tail_mean(
        forbidden_point_violation,
        forbidden_tail_ratio,
    )

    start_yaw = _poses_for_batch(
        start_pose,
        batch_size,
        trajectory.dtype,
        device,
        "start_pose",
    )[:, 2]
    goal_yaw = _poses_for_batch(
        goal_pose,
        batch_size,
        trajectory.dtype,
        device,
        "goal_pose",
    )[:, 2]
    yaw_diff_start = torch.atan2(
        torch.sin(yaw[:, 0] - start_yaw),
        torch.cos(yaw[:, 0] - start_yaw),
    )
    yaw_diff_end = torch.atan2(
        torch.sin(yaw[:, -1] - goal_yaw),
        torch.cos(yaw[:, -1] - goal_yaw),
    )
    endpoint_cost = (
        torch.abs(yaw_diff_start) + torch.abs(yaw_diff_end)
    ) / np.pi

    path_length = segment_length.sum(dim=1)
    map_diagonal = math.hypot(
        width * resolution,
        height * resolution,
    )
    normalized_length = path_length / max(map_diagonal, 1e-6)

    dx = x[:, 1:] - x[:, :-1]
    dy = y[:, 1:] - y[:, :-1]
    dyaw = torch.atan2(
        torch.sin(yaw[:, 1:] - yaw[:, :-1]),
        torch.cos(yaw[:, 1:] - yaw[:, :-1]),
    )
    ddx = dx[:, 1:] - dx[:, :-1]
    ddy = dy[:, 1:] - dy[:, :-1]
    ddyaw = torch.atan2(
        torch.sin(dyaw[:, 1:] - dyaw[:, :-1]),
        torch.cos(dyaw[:, 1:] - dyaw[:, :-1]),
    )
    third_x = ddx[:, 1:] - ddx[:, :-1]
    third_y = ddy[:, 1:] - ddy[:, :-1]
    third_yaw = torch.atan2(
        torch.sin(ddyaw[:, 1:] - ddyaw[:, :-1]),
        torch.cos(ddyaw[:, 1:] - ddyaw[:, :-1]),
    )
    third_difference_cost = torch.mean(
        third_x.square() + third_y.square() + third_yaw.square(),
        dim=1,
    )

    weighted_forbidden = float(forbidden_weight) * forbidden_cost
    weighted_stability = float(stability_weight) * stability_cost
    weighted_curvature = float(curvature_weight) * curvature_cost
    if float(endpoint_yaw_weight) != 0.0:
        raise ValueError(
            "endpoint_yaw_weight must be zero: endpoint yaw is a 44D "
            "representation invariant and is no longer an optimization term."
        )
    weighted_endpoint_yaw = torch.zeros_like(endpoint_cost)
    weighted_regularization = (
        float(regularization_weight) * third_difference_cost
    )
    task_cost = (
        weighted_forbidden
        + weighted_stability
        + weighted_curvature
    )
    total = task_cost + weighted_regularization

    def point_summary(prefix, values):
        return {
            f"{prefix}_mean": values.mean(dim=1),
            f"{prefix}_max": values.amax(dim=1),
        }

    components = {
        "forbidden_region": forbidden_cost,
        "stability": stability_cost,
        "curvature": curvature_cost,
        "endpoint_yaw": endpoint_cost,
        "regularization": third_difference_cost,
        "path_length": path_length,
        "normalized_length": normalized_length,
        "third_difference_regularization": third_difference_cost,
        "weighted_forbidden_region": weighted_forbidden,
        "weighted_stability": weighted_stability,
        "weighted_curvature": weighted_curvature,
        "weighted_endpoint_yaw": weighted_endpoint_yaw,
        "weighted_regularization": weighted_regularization,
        "task_cost": task_cost,
        "regularized_task_cost": total,
        "total": total,
        "min_stability_margin": stability.amin(dim=1),
        "curvature_max": curvature.amax(dim=1),
        "analytic_speed_min": analytic_speed.amin(dim=1),
        "analytic_yaw_backward_scale_min": yaw_backward_scale.amin(dim=1),
        "composite_clearance_min": composite_clearance_forbidden.amin(dim=1),
        "box_signed_distance_min": box_constraint_signed_distance.amin(dim=1),
        "mask_signed_distance_min": mask_signed_distance_for_metrics.amin(dim=1),
        **point_summary("stability_violation", stability_point_violation),
        **point_summary("curvature_violation", curvature_point_violation),
        **point_summary("turning_violation", turning_violation),
        **point_summary(
            "raw_turning_violation",
            raw_turning_violation,
        ),
        **point_summary(
            "short_segment_violation",
            short_segment_point_violation,
        ),
        **point_summary(
            "forbidden_violation",
            forbidden_point_violation,
        ),
        "stability_violation_ratio": (
            stability < float(d_safe)
        ).float().mean(dim=1),
        "curvature_violation_ratio": (
            curvature > float(curvature_limit)
        ).float().mean(dim=1),
        "forbidden_violation_ratio": (
            composite_clearance_forbidden < 0.0
        ).float().mean(dim=1),
        # 以下两个仅用于失败原因细分，不再是独立优化项。
        "box_component_violation_max": box_violation_meters.amax(dim=1),
        "box_component_violation_ratio": (
            box_constraint_signed_distance < 0.0
        ).float().mean(dim=1),
        "mask_component_violation_max": F.relu(
            -mask_signed_distance_for_metrics
        ).amax(dim=1),
        "mask_component_violation_ratio": (
            mask_signed_distance_for_metrics < 0.0
        ).float().mean(dim=1),
    }
    if not return_per_sample:
        total = total.mean()
        components = {
            key: value.mean() for key, value in components.items()
        }
    if return_components:
        return total, components
    return total
