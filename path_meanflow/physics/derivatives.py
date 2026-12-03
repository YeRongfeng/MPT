"""Stable yaw and curvature derivatives for differentiable path costs."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from path_meanflow.config import DENSE_TRAJECTORY_POINTS, SAFETY_COST_CONFIG


def top_tail_mean(values, ratio=0.05):
    """返回每个样本最坏 ``ratio`` 比例点的均值。

    Args:
        values: 形状为 (B, N) 的逐点代价/违规量。
        ratio: 轨迹尾部比例，范围为 (0, 1]。
    """
    if values.ndim != 2:
        raise ValueError(f"values must have shape (B, N), got {tuple(values.shape)}")
    if values.shape[1] == 0:
        raise ValueError("values must contain at least one trajectory point")
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")

    k = max(1, math.ceil(values.shape[1] * ratio))
    return torch.topk(values, k=k, dim=1, largest=True, sorted=False).values.mean(dim=1)


def stable_analytic_curvature_violation(
    first_derivative,
    second_derivative,
    *,
    curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
    minimum_segment_meters=SAFETY_COST_CONFIG.curvature_min_segment_meters,
    num_trajectory_points=DENSE_TRAJECTORY_POINTS,
    softplus_beta: float | None = None,
):
    """Return a well-conditioned surrogate for ``curvature > limit``.

    The exact inequality is

    ``|p' x p''| - kappa_max * ||p'||^3 <= 0``.

    Optimizing the usual quotient directly is ill-conditioned near a local
    stationary point.  We therefore optimize its algebraic positive margin
    and normalize by a denominator with a physical speed floor. The optional
    softplus gives a gradient on both sides of the training limit. Hard
    acceptance uses the separate analytic curvature audit.
    """
    first = torch.as_tensor(first_derivative)
    second = torch.as_tensor(
        second_derivative,
        dtype=first.dtype,
        device=first.device,
    )
    if first.shape != second.shape or first.ndim != 3 or first.shape[-1] != 2:
        raise ValueError(
            "analytic derivatives must have matching shape (B,N,2), got "
            f"{tuple(first.shape)} and {tuple(second.shape)}"
        )
    if first.shape[1] != int(num_trajectory_points):
        raise ValueError(
            "num_trajectory_points does not match analytic derivatives: "
            f"{num_trajectory_points} versus {first.shape[1]}"
        )
    if float(curvature_limit) <= 0.0:
        raise ValueError("curvature_limit must be positive")
    if float(minimum_segment_meters) <= 0.0:
        raise ValueError("minimum_segment_meters must be positive")

    speed = torch.linalg.vector_norm(first, dim=-1)
    cross = torch.abs(
        first[..., 0] * second[..., 1]
        - first[..., 1] * second[..., 0]
    )
    speed_cubed = speed.pow(3)
    algebraic_margin = cross - float(curvature_limit) * speed_cubed
    # For a uniform t grid, ||p'|| * dt approximates segment length.
    # This ties the conditioning floor to the existing physical degeneracy
    # threshold instead of introducing an unrelated tunable constant.
    speed_floor = float(minimum_segment_meters) * max(
        int(num_trajectory_points) - 1,
        1,
    )
    normalization = float(curvature_limit) * (
        speed_cubed + speed_floor**3
    )
    if softplus_beta is None:
        violation = F.relu(algebraic_margin) / normalization
    else:
        signed_ratio = algebraic_margin / normalization
        violation = F.softplus(softplus_beta * signed_ratio) / softplus_beta
    return violation, speed


class _StableAtan2(torch.autograd.Function):
    """Exact atan2 forward with a bounded low-speed backward denominator."""

    @staticmethod
    def forward(ctx, y, x, denominator_floor):
        ctx.save_for_backward(y, x)
        ctx.denominator_floor = float(denominator_floor)
        return torch.atan2(y, x)

    @staticmethod
    def backward(ctx, grad_output):
        y, x = ctx.saved_tensors
        denominator = (x.square() + y.square()).clamp_min(
            ctx.denominator_floor**2
        )
        grad_y = grad_output * x / denominator
        grad_x = -grad_output * y / denominator
        return grad_y, grad_x, None


def stable_analytic_yaw(
    first_derivative,
    *,
    minimum_segment_meters=SAFETY_COST_CONFIG.curvature_min_segment_meters,
    num_trajectory_points=DENSE_TRAJECTORY_POINTS,
):
    """Return exact tangent yaw with bounded gradients near zero speed."""
    first = torch.as_tensor(first_derivative)
    if first.ndim != 3 or first.shape[-1] != 2:
        raise ValueError(
            "analytic first derivative must have shape (B,N,2), got "
            f"{tuple(first.shape)}"
        )
    if first.shape[1] != int(num_trajectory_points):
        raise ValueError(
            "num_trajectory_points does not match analytic derivative: "
            f"{num_trajectory_points} versus {first.shape[1]}"
        )
    speed_floor = float(minimum_segment_meters) * max(
        int(num_trajectory_points) - 1,
        1,
    )
    yaw = _StableAtan2.apply(
        first[..., 1],
        first[..., 0],
        speed_floor,
    )
    speed = torch.linalg.vector_norm(first, dim=-1)
    backward_scale = torch.clamp(
        speed.square() / max(speed_floor**2, 1e-12),
        max=1.0,
    )
    return yaw, backward_scale


def discrete_turning_curvature(
    traj_xy,
    min_segment_length=SAFETY_COST_CONFIG.curvature_min_segment_meters,
):
    """用“相邻线段转角 / 局部弧长”计算离散曲率。

    相比三点外接圆公式，该定义在三点共线但运动方向相反时不会
    退化为零：正向直线的转角为 0，180 度掉头的转角为 pi。

    Args:
        traj_xy: (B, N, 2) 轨迹。

    Returns:
        (B, N-2) 离散曲率。
    """
    if traj_xy.ndim != 3 or traj_xy.shape[-1] != 2:
        raise ValueError(f"traj_xy must have shape (B,N,2), got {tuple(traj_xy.shape)}")
    if traj_xy.shape[1] < 3:
        raise ValueError("traj_xy must contain at least three points")

    incoming = traj_xy[:, 1:-1, :] - traj_xy[:, :-2, :]
    outgoing = traj_xy[:, 2:, :] - traj_xy[:, 1:-1, :]
    incoming_length = torch.linalg.vector_norm(incoming, dim=-1)
    outgoing_length = torch.linalg.vector_norm(outgoing, dim=-1)

    cross = incoming[..., 0] * outgoing[..., 1] - incoming[..., 1] * outgoing[..., 0]
    dot = torch.sum(incoming * outgoing, dim=-1)
    turning_angle = torch.atan2(torch.abs(cross), dot)  # [0, pi]
    degenerate = (
        (incoming_length < float(min_segment_length))
        | (outgoing_length < float(min_segment_length))
    )
    # 重复/极短点不能被误判为零曲率；给出有限但显著的违规值。
    turning_angle = torch.where(
        degenerate,
        torch.full_like(turning_angle, np.pi),
        turning_angle,
    )
    local_arc_length = 0.5 * (incoming_length + outgoing_length)
    return turning_angle / local_arc_length.clamp_min(
        float(min_segment_length)
    )
