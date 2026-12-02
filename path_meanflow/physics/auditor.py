"""Shared physical hard validity metrics."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from path_meanflow.config import SAFETY_COST_CONFIG
from .sampling import (
    _poses_for_batch,
    _box_signed_distance_at_xy,
    _interpolate_segment_points,
    _sample_cost_map_on_dense_trajectory,
    _sample_mask,
    build_signed_mask_distance_map,
)


@torch.no_grad()
def trajectory_validity_metrics(
    trajectory,
    stability_cost_map,
    map_info,
    *,
    analytic_yaw=None,
    analytic_curvature=None,
    analytic_curvature_audit=None,
    mask=None,
    signed_mask_distance_map=None,
    mask_trajectory=None,
    mask_map_info=None,
    d_safe=SAFETY_COST_CONFIG.hard_stability_margin_meters,
    curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
    boundary_safe_pixels=SAFETY_COST_CONFIG.boundary_safe_pixels,
    constraint_epsilon=SAFETY_COST_CONFIG.hard_constraint_epsilon,
    max_path_length_ratio=SAFETY_COST_CONFIG.max_path_length_ratio,
    start_pose=None,
    goal_pose=None,
    endpoint_position_tolerance_m=0.20,
    endpoint_tangent_yaw=None,
    endpoint_yaw_is_hard_constraint=(
        SAFETY_COST_CONFIG.endpoint_yaw_is_hard_constraint
    ),
    start_yaw_tolerance_rad=SAFETY_COST_CONFIG.start_yaw_tolerance_rad,
    goal_yaw_tolerance_rad=SAFETY_COST_CONFIG.goal_yaw_tolerance_rad,
    condition_ids=None,
):
    """按与特权 cost 相同的采样与坐标执行 hard validity。

    倾覆硬条件是稳定性余量严格大于 ``d_safe``。论文评价默认
    ``hard_stability_margin_meters=0``：余量 > 0 即未倾覆。Stage 2 软代价
    仍用 ``d_safe_meters``，搜索器也可另设规划余量。

    ``analytic_curvature`` 必须与稠密轨迹逐点对齐，用于积分统计。可选的
    ``analytic_curvature_audit`` 可以使用更密的解析采样；提供时，它决定
    最大绝对曲率、``curvature_ok`` 和 strict validity，避免稀疏
    积分网格漏掉局部峰值。三阶差分只报告、不作为硬约束。长度是独立
    质量门槛，不混入 ``strict_valid``。safe@K 只有在显式提供
    condition_ids（或 batch=1）时才计算，避免把多个 condition 混成一组。
    有任务端点时同时检查位置。原生前进样条的 analytic_yaw 来自切向；
    带独立车身角的路径须另提供 (B,2) 实际始末切向供定向任务验收。
    """
    trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
    if trajectory.ndim == 2:
        trajectory = trajectory.unsqueeze(0)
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
    mask_map_info = map_info if mask_map_info is None else mask_map_info
    x, y, yaw, stability = _sample_cost_map_on_dense_trajectory(
        traj_xy,
        analytic_yaw,
        stability_cost_map,
        map_info,
        traj_xy.device,
    )
    if analytic_curvature is None:
        raise ValueError(
            "Production hard-validity requires analytic_curvature from "
            "B-spline p'(t), p''(t)."
        )
    curvature = torch.as_tensor(
        analytic_curvature,
        dtype=traj_xy.dtype,
        device=traj_xy.device,
    ).abs()
    if curvature.shape != traj_xy.shape[:2]:
        raise ValueError(
            f"analytic_curvature must be {tuple(traj_xy.shape[:2])}, got "
            f"{tuple(curvature.shape)}"
        )
    batch_size = traj_xy.shape[0]
    if analytic_curvature_audit is None:
        curvature_audit = curvature
    else:
        curvature_audit = torch.as_tensor(
            analytic_curvature_audit,
            dtype=traj_xy.dtype,
            device=traj_xy.device,
        ).abs()
        if (
            curvature_audit.ndim != 2
            or curvature_audit.shape[0] != batch_size
            or curvature_audit.shape[1] == 0
        ):
            raise ValueError(
                "analytic_curvature_audit must have shape (B,M), M>0; "
                f"expected B={batch_size}, got {tuple(curvature_audit.shape)}"
            )
    hard_max_curvature = curvature_audit.amax(dim=1)
    resolution = float(map_info['resolution'])
    width, height, _ = map_info['size']
    stability_violation = F.relu(float(d_safe) - stability)
    curvature_violation = F.relu(curvature - float(curvature_limit))
    hard_curvature_violation = F.relu(
        hard_max_curvature - float(curvature_limit)
    )
    box_signed_distance = _box_signed_distance_at_xy(
        traj_xy,
        map_info,
        boundary_safe_pixels,
    )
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
    box_violation = F.relu(-box_constraint_signed_distance)
    stable = stability.amin(dim=1) > float(d_safe)
    curvature_ok = hard_curvature_violation <= float(constraint_epsilon)
    box_component_ok = (
        box_constraint_signed_distance.amin(dim=1)
        >= -float(constraint_epsilon)
    )
    mask_signed_distance = torch.full_like(
        x,
        float(map_info["resolution"]) * max(width, height),
    )
    mask_hard_signed_distance = mask_signed_distance
    mask_segment_signed_distance = torch.empty(
        (batch_size, 0),
        dtype=traj_xy.dtype,
        device=traj_xy.device,
    )
    mask_segment_soft_signed_distance = torch.empty(
        (batch_size, 0),
        dtype=traj_xy.dtype,
        device=traj_xy.device,
    )
    if mask is None:
        mask_component_ok = torch.ones_like(box_component_ok)
    else:
        if signed_mask_distance_map is None:
            signed_mask_distance_map = build_signed_mask_distance_map(
                mask,
                mask_map_info,
                device=traj_xy.device,
            )
        mask_signed_distance = _sample_mask(
            mask_xy,
            signed_mask_distance_map,
            mask_map_info,
        )
        mask_hard_signed_distance = _sample_mask(
            mask_xy,
            signed_mask_distance_map,
            mask_map_info,
            mode="nearest",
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
                mode="nearest",
            )
            mask_segment_soft_signed_distance = _sample_mask(
                mask_segment_points,
                signed_mask_distance_map,
                mask_map_info,
                mode="bilinear",
            )
        mask_constraint_signed_distance = torch.cat(
            [mask_hard_signed_distance, mask_segment_signed_distance],
            dim=1,
        )
        mask_component_ok = (
            mask_constraint_signed_distance.amin(dim=1)
            >= -float(constraint_epsilon)
        )
    if mask is None:
        mask_constraint_signed_distance = mask_hard_signed_distance
    segment_composite_clearance = (
        segment_box_signed_distance
        if mask is None
        else torch.minimum(
            mask_segment_signed_distance,
            segment_box_signed_distance,
        )
    )
    segment_composite_soft_clearance = (
        segment_box_signed_distance
        if mask is None
        else torch.minimum(
            mask_segment_soft_signed_distance,
            segment_box_signed_distance,
        )
    )
    composite_clearance = torch.minimum(
        mask_signed_distance,
        box_signed_distance,
    )
    hard_composite_clearance = torch.cat(
        [
            torch.minimum(mask_hard_signed_distance, box_signed_distance),
            segment_composite_clearance,
        ],
        dim=1,
    )
    forbidden_region_ok = (
        hard_composite_clearance.amin(dim=1)
        >= -float(constraint_epsilon)
    )

    segment_length = torch.linalg.vector_norm(
        traj_xy[:, 1:] - traj_xy[:, :-1],
        dim=-1,
    )
    normalized_forbidden_violation = F.relu(
        -composite_clearance
    ) / max(resolution, 1e-6)
    hard_normalized_forbidden_violation = F.relu(
        -hard_composite_clearance
    ) / max(resolution, 1e-6)
    normalized_stability_violation = stability_violation / max(
        float(d_safe), 1e-6
    )
    normalized_curvature_violation = curvature_violation / max(
        float(curvature_limit), 1e-6
    )
    normalized_hard_curvature_violation = (
        hard_curvature_violation / max(float(curvature_limit), 1e-6)
    )
    violation_density = torch.sqrt(
        normalized_forbidden_violation.square()
        + normalized_stability_violation.square()
        + normalized_curvature_violation.square()
    )
    violation_max_normalized = torch.sqrt(
        hard_normalized_forbidden_violation.amax(dim=1).square()
        + normalized_stability_violation.amax(dim=1).square()
        + normalized_hard_curvature_violation.square()
    )
    interior_count = (
        segment_points.shape[1] // max(traj_xy.shape[1] - 1, 1)
    )
    if interior_count > 0:
        intervals = interior_count + 1
        interior_forbidden = F.relu(
            -segment_composite_soft_clearance
        ) / max(resolution, 1e-6)
        non_forbidden_density = torch.sqrt(
            normalized_stability_violation.square()
            + normalized_curvature_violation.square()
        )
        fractions = torch.arange(
            1,
            intervals,
            dtype=traj_xy.dtype,
            device=traj_xy.device,
        ) / float(intervals)
        interior_non_forbidden = (
            non_forbidden_density[:, :-1, None]
            + fractions[None, None, :]
            * (
                non_forbidden_density[:, 1:, None]
                - non_forbidden_density[:, :-1, None]
            )
        )
        density_grid = torch.cat(
            [
                violation_density[:, :-1, None],
                torch.sqrt(
                    interior_forbidden.reshape(
                        batch_size,
                        traj_xy.shape[1] - 1,
                        interior_count,
                    ).square()
                    + interior_non_forbidden.square()
                ),
                violation_density[:, 1:, None],
            ],
            dim=-1,
        )
        subsegment_length = segment_length / float(intervals)
        violation_integral_normalized_m = (
            0.5
            * (density_grid[..., :-1] + density_grid[..., 1:])
            * subsegment_length[..., None]
        ).sum(dim=(-1, -2))
    else:
        violation_integral_normalized_m = (
            0.5
            * (violation_density[:, :-1] + violation_density[:, 1:])
            * segment_length
        ).sum(dim=1)
    robust_margin_normalized = torch.stack(
        [
            hard_composite_clearance.amin(dim=1) / max(resolution, 1e-6),
            (stability.amin(dim=1) - float(d_safe))
            / max(float(d_safe), 1e-6),
            (float(curvature_limit) - hard_max_curvature)
            / max(float(curvature_limit), 1e-6),
        ],
        dim=1,
    ).amin(dim=1)
    path_length = segment_length.sum(dim=1)
    map_diagonal = math.hypot(
        width * resolution,
        height * resolution,
    )
    path_length_ratio = path_length / max(map_diagonal, 1e-6)
    length_ok = path_length_ratio <= float(max_path_length_ratio)

    dx = x[:, 1:] - x[:, :-1]
    dy = y[:, 1:] - y[:, :-1]
    ddx = dx[:, 1:] - dx[:, :-1]
    ddy = dy[:, 1:] - dy[:, :-1]
    third_difference_regularization = (
        (ddx[:, 1:] - ddx[:, :-1]).square()
        + (ddy[:, 1:] - ddy[:, :-1]).square()
    ).mean(dim=1)
    if (
        endpoint_yaw_is_hard_constraint
        and (start_pose is None or goal_pose is None)
    ):
        raise ValueError(
            "启用 endpoint yaw hard constraint 时必须提供 start_pose/goal_pose"
        )
    # 关闭 yaw 硬约束时允许省略姿态；此时用轨迹自身端点切向作为占位，
    # 只为保持诊断字段数值良好，不会参与 strict validity。
    if start_pose is None:
        start_pose = torch.cat([traj_xy[:, 0], yaw[:, 0:1]], dim=1)
    if goal_pose is None:
        goal_pose = torch.cat([traj_xy[:, -1], yaw[:, -1:]], dim=1)
    start = _poses_for_batch(
        start_pose,
        batch_size,
        trajectory.dtype,
        traj_xy.device,
        "start_pose",
    )
    goal = _poses_for_batch(
        goal_pose,
        batch_size,
        trajectory.dtype,
        traj_xy.device,
        "goal_pose",
    )
    start_position_error = torch.linalg.vector_norm(traj_xy[:, 0] - start[:, :2], dim=1)
    goal_position_error = torch.linalg.vector_norm(traj_xy[:, -1] - goal[:, :2], dim=1)
    endpoint_position_ok = (
        (start_position_error <= float(endpoint_position_tolerance_m) + float(constraint_epsilon))
        & (goal_position_error <= float(endpoint_position_tolerance_m) + float(constraint_epsilon))
    )
    start_yaw, goal_yaw = start[:, 2], goal[:, 2]
    start_yaw_error = torch.abs(
        torch.atan2(
            torch.sin(yaw[:, 0] - start_yaw),
            torch.cos(yaw[:, 0] - start_yaw),
        )
    )
    goal_yaw_error = torch.abs(
        torch.atan2(
            torch.sin(yaw[:, -1] - goal_yaw),
            torch.cos(yaw[:, -1] - goal_yaw),
        )
    )
    start_tangent_error, goal_tangent_error = start_yaw_error, goal_yaw_error
    if endpoint_tangent_yaw is not None:
        tangents = torch.as_tensor(endpoint_tangent_yaw, dtype=yaw.dtype, device=yaw.device)
        if tangents.shape != (batch_size, 2):
            raise ValueError("endpoint_tangent_yaw must have shape (B,2)")
        differences = tangents - torch.stack([start_yaw, goal_yaw], dim=1)
        start_tangent_error, goal_tangent_error = torch.atan2(
            differences.sin(), differences.cos()
        ).abs().unbind(dim=1)
    if endpoint_yaw_is_hard_constraint:
        endpoint_yaw_ok = (
            (start_yaw_error <= float(start_yaw_tolerance_rad))
            & (goal_yaw_error <= float(goal_yaw_tolerance_rad))
            & (start_tangent_error <= float(start_yaw_tolerance_rad))
            & (goal_tangent_error <= float(goal_yaw_tolerance_rad))
        )
    else:
        endpoint_yaw_ok = torch.ones_like(box_component_ok)
    finite_ok = (
        torch.isfinite(traj_xy).flatten(1).all(dim=1)
        & torch.isfinite(stability).all(dim=1)
        & torch.isfinite(curvature).all(dim=1)
        & torch.isfinite(curvature_audit).all(dim=1)
        & torch.isfinite(mask_constraint_signed_distance).all(dim=1)
    )
    strict_valid = (
        finite_ok
        & stable
        & curvature_ok
        & forbidden_region_ok
        & endpoint_position_ok
        & endpoint_yaw_ok
    )
    quality_ok = length_ok
    accepted = strict_valid & quality_ok

    safe_at_k_by_condition = None
    accepted_at_k_by_condition = None
    safe_at_k_rate = None
    accepted_at_k_rate = None
    if condition_ids is not None:
        condition_ids = torch.as_tensor(
            condition_ids,
            device=traj_xy.device,
        ).flatten()
        if condition_ids.numel() != batch_size:
            raise ValueError(
                "condition_ids 数量必须等于轨迹 batch，"
                f"实际为 {condition_ids.numel()} 和 {batch_size}"
            )
        unique_ids = torch.unique(condition_ids, sorted=True)
        safe_at_k_by_condition = torch.stack(
            [strict_valid[condition_ids == key].any() for key in unique_ids]
        )
        accepted_at_k_by_condition = torch.stack(
            [accepted[condition_ids == key].any() for key in unique_ids]
        )
        safe_at_k_rate = safe_at_k_by_condition.float().mean()
        accepted_at_k_rate = accepted_at_k_by_condition.float().mean()
    elif batch_size == 1:
        safe_at_k_by_condition = strict_valid.clone()
        accepted_at_k_by_condition = accepted.clone()
        safe_at_k_rate = strict_valid.float().mean()
        accepted_at_k_rate = accepted.float().mean()

    return {
        # ``valid`` 保留为专家接受别名；物理可行性请显式读取 strict_valid。
        'valid': accepted,
        'accepted': accepted,
        'strict_valid': strict_valid,
        'quality_ok': quality_ok,
        'valid_rate': accepted.float().mean(),
        'strict_valid_rate': strict_valid.float().mean(),
        'safe_at_k': safe_at_k_rate,
        'safe_at_k_by_condition': safe_at_k_by_condition,
        'accepted_at_k': accepted_at_k_rate,
        'accepted_at_k_by_condition': accepted_at_k_by_condition,
        'min_stability_margin': stability.amin(dim=1),
        # Hard maximum may come from a denser analytic audit grid.
        'max_curvature': hard_max_curvature,
        'dense_max_curvature': curvature.amax(dim=1),
        'curvature_audit_points': torch.full(
            (batch_size,),
            int(curvature_audit.shape[1]),
            dtype=torch.long,
            device=traj_xy.device,
        ),
        'stability_violation_max': stability_violation.amax(dim=1),
        'stability_violation_mean': stability_violation.mean(dim=1),
        'stability_violation_ratio': (
            stability_violation > float(constraint_epsilon)
        ).float().mean(dim=1),
        'curvature_violation_max': hard_curvature_violation,
        'curvature_violation_mean': curvature_violation.mean(dim=1),
        'curvature_violation_ratio': (
            curvature_violation > float(constraint_epsilon)
        ).float().mean(dim=1),
        # Unified Stage-2 operator-audit quantities.  The integral has physical
        # arc-length units (metres); all violation components are normalized by
        # their corresponding hard-constraint scale.
        'violation_max_normalized': violation_max_normalized,
        'violation_integral_normalized_m': (
            violation_integral_normalized_m
        ),
        'robust_margin_normalized': robust_margin_normalized,
        'box_violation_max': box_violation.amax(dim=1),
        'box_violation_mean': box_violation.mean(dim=1),
        'box_violation_ratio': (
            box_violation > float(constraint_epsilon)
        ).float().mean(dim=1),
        'mask_signed_distance_min': mask_constraint_signed_distance.amin(dim=1),
        'mask_segment_sample_count': torch.full(
            (batch_size,),
            int(mask_segment_signed_distance.shape[1]),
            dtype=torch.long,
            device=traj_xy.device,
        ),
        'box_signed_distance_min': box_signed_distance.amin(dim=1),
        'composite_clearance_min': hard_composite_clearance.amin(dim=1),
        'forbidden_violation_max': F.relu(
            -hard_composite_clearance
        ).amax(dim=1),
        'forbidden_violation_mean': F.relu(
            -hard_composite_clearance
        ).mean(dim=1),
        'forbidden_violation_ratio': (
            hard_composite_clearance < -float(constraint_epsilon)
        ).float().mean(dim=1),
        'mask_violation_max': F.relu(
            -mask_constraint_signed_distance
        ).amax(dim=1),
        'mask_violation_mean': F.relu(
            -mask_constraint_signed_distance
        ).mean(dim=1),
        'mask_violation_ratio': (
            mask_constraint_signed_distance < -float(constraint_epsilon)
        ).float().mean(dim=1),
        'path_length': path_length,
        'path_length_ratio': path_length_ratio,
        'third_difference_regularization': third_difference_regularization,
        'start_position_error_m': start_position_error,
        'goal_position_error_m': goal_position_error,
        'endpoint_position_ok': endpoint_position_ok,
        'start_yaw_error': start_yaw_error,
        'goal_yaw_error': goal_yaw_error,
        'start_tangent_yaw_error': start_tangent_error,
        'goal_tangent_yaw_error': goal_tangent_error,
        'endpoint_yaw_ok': endpoint_yaw_ok,
        'third_difference_is_hard_constraint': torch.zeros_like(accepted),
        'stability_ok': stable,
        'curvature_ok': curvature_ok,
        'forbidden_region_ok': forbidden_region_ok,
        # 仅用于区分失败来自内部 mask 还是矩形边界，不再独立进入 strict。
        'box_component_ok': box_component_ok,
        'mask_component_ok': mask_component_ok,
        # 兼容现有日志读取；语义明确为子诊断，不是两个独立 hard 项。
        'box_ok': box_component_ok,
        'mask_ok': mask_component_ok,
        'length_ok': length_ok,
        'finite_ok': finite_ok,
    }
