"""Raster sampling, metric distances, and stable geometric derivatives."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from path_meanflow.config import SAFETY_COST_CONFIG


def _match_cost_map_batch(occ, batch_size, device):
    """将 (B_map, C, D, H, W) 代价图对齐到轨迹 batch。"""
    b_map = occ.shape[0]
    if b_map == batch_size:
        return occ
    if b_map == 1:
        return occ.expand(batch_size, -1, -1, -1, -1)
    if batch_size % b_map == 0:
        repeats_per_map = batch_size // b_map
        map_idx = torch.arange(batch_size, device=device) // repeats_per_map
        return occ[map_idx]

    raise ValueError(
        f"occupancy-map batch ({b_map}) cannot be aligned with trajectory batch "
        f"({batch_size})"
    )


def _sample_cost_map_at_xy_yaw(xy, yaw, occupancy_map, map_info, device):
    """按显式 ``(x, y, yaw)`` 在 yaw-aware 代价图上可微采样。

    轨迹 cost 和端点任务可行性预检查共用本函数，避免两处的坐标轴、
    周期 yaw 插值或边界处理悄悄不一致。
    """
    xy = torch.as_tensor(xy, dtype=torch.float32, device=device)
    yaw = torch.as_tensor(yaw, dtype=xy.dtype, device=device)
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError(f"xy 必须为 (B,N,2)，实际为 {tuple(xy.shape)}")
    if yaw.shape != xy.shape[:2]:
        raise ValueError(
            f"yaw 必须为 (B,N)，实际为 {tuple(yaw.shape)}，"
            f"xy 为 {tuple(xy.shape)}"
        )
    batch_size, num_points, _ = xy.shape
    origin = map_info['origin']
    resolution = float(map_info['resolution'])
    W, H, D = map_info['size']

    if resolution <= 0.0:
        raise ValueError(f"map resolution must be positive, got {resolution}")
    if min(W, H, D) < 2:
        raise ValueError(f"map dimensions must all be at least 2, got {(W, H, D)}")

    x = xy[:, :, 0]
    y = xy[:, :, 1]

    # ``origin`` is the lower map boundary, while each H/W element describes
    # a grid cell selected by floor((coord-origin)/resolution).  ESDF samples
    # therefore live at cell centers, not at the lower cell edges.
    x_idx = torch.clamp(
        (x - origin[0]) / resolution - 0.5,
        0.0,
        float(W - 1),
    )
    y_idx = torch.clamp(
        (y - origin[1]) / resolution - 0.5,
        0.0,
        float(H - 1),
    )
    yaw_rel = torch.remainder(yaw - origin[2], 2.0 * np.pi)
    yaw_idx = yaw_rel / (2.0 * np.pi / D)

    grid = torch.stack([
        (x_idx / (W - 1)) * 2.0 - 1.0,
        (y_idx / (H - 1)) * 2.0 - 1.0,
        # 后面会追加第0个 yaw bin，深度变为 D+1；align_corners=True
        # 时用 D 作分母，确保最后一格可周期插值回第0格。
        (yaw_idx / D) * 2.0 - 1.0,
    ], dim=-1).view(batch_size, num_points, 1, 1, 3)

    occ = torch.as_tensor(occupancy_map, dtype=xy.dtype, device=device)

    # 兼容 (D,H,W)/(H,W,D) 以及它们的 batch 形式。
    if occ.ndim == 3:
        if occ.shape[-1] == D and occ.shape[0] == H and occ.shape[1] == W:
            occ = occ.permute(2, 0, 1).contiguous()
        if tuple(occ.shape) != (D, H, W):
            raise ValueError(
                f"occupancy_map spatial shape must be (D,H,W) or (H,W,D), got "
                f"{tuple(occ.shape)}"
            )
        occ = occ.unsqueeze(0).unsqueeze(0)
    elif occ.ndim == 4:
        if occ.shape[-1] == D and occ.shape[1] == H and occ.shape[2] == W:
            occ = occ.permute(0, 3, 1, 2).contiguous()
        if tuple(occ.shape[1:]) != (D, H, W):
            raise ValueError(
                f"batched occupancy_map spatial shape must be (D,H,W) or (H,W,D), "
                f"got {tuple(occ.shape[1:])}"
            )
        occ = occ.unsqueeze(1)
    elif occ.ndim == 5:
        if occ.shape[1] != 1 or tuple(occ.shape[2:]) != (D, H, W):
            raise ValueError(
                "5D occupancy_map must have shape (B_map,1,D,H,W), got "
                f"{tuple(occ.shape)}"
            )
    else:
        raise ValueError(f"Unsupported occupancy_map shape: {tuple(occ.shape)}")

    occ = _match_cost_map_batch(occ, batch_size, device)
    occ = torch.cat([occ, occ[:, :, :1]], dim=2)
    occ_vals = F.grid_sample(
        occ,
        grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True,
    )
    occ_vals = occ_vals[:, 0, :, 0, 0]
    return occ_vals


def _sample_cost_map_on_dense_trajectory(
    traj_xy,
    analytic_yaw,
    occupancy_map,
    map_info,
    device,
):
    """
    使用 B-spline 解析切向 yaw，并在 (x, y, yaw) 代价图上可微采样。

    Returns:
        x, y, yaw, occ_vals，形状均为 (B, N)。
    """
    traj_xy = torch.as_tensor(traj_xy, dtype=torch.float32, device=device)
    if analytic_yaw is None:
        raise ValueError(
            "Production geometry requires analytic_yaw from B-spline p'(t); "
            "finite-difference yaw is not accepted."
        )
    yaw = torch.as_tensor(
        analytic_yaw, dtype=traj_xy.dtype, device=device
    )
    if yaw.shape != traj_xy.shape[:2]:
        raise ValueError(
            f"analytic_yaw must be {tuple(traj_xy.shape[:2])}, got "
            f"{tuple(yaw.shape)}"
        )
    occ_vals = _sample_cost_map_at_xy_yaw(
        traj_xy,
        yaw,
        occupancy_map,
        map_info,
        device,
    )
    x = traj_xy[:, :, 0]
    y = traj_xy[:, :, 1]
    return x, y, yaw, occ_vals


def _yaw_candidates_for_interval(center, tolerance, origin, bins):
    """返回周期 yaw 区间端点及其中所有插值网格节点。

    yaw 维采用分段线性插值，所以闭区间内的最大 stability 必然出现在
    区间端点或 yaw 网格节点；不需要依赖任意的密集采样数量。
    """
    center = float(center)
    tolerance = float(tolerance)
    if tolerance < 0.0:
        raise ValueError("yaw tolerance 不能为负数")
    step = 2.0 * math.pi / int(bins)
    values = [center - tolerance, center, center + tolerance]
    lower = center - tolerance
    upper = center + tolerance
    first = math.ceil((lower - float(origin)) / step)
    last = math.floor((upper - float(origin)) / step)
    values.extend(float(origin) + index * step for index in range(first, last + 1))
    return sorted(set(values))


def endpoint_stability_feasibility(
    start_pose,
    goal_pose,
    stability_cost_map,
    map_info,
    *,
    d_safe=SAFETY_COST_CONFIG.hard_stability_margin_meters,
    start_yaw_tolerance_rad=0.0,
    goal_yaw_tolerance_rad=0.0,
    constraint_epsilon=0.0,
):
    """检查固定端点姿态是否满足 stability hard threshold。

    当前 44D 表示固定起终点位置和 yaw，因此默认只评估 pose 中的 exact
    yaw（tolerance=0）。只有调用者所审计的表示确实允许端点 yaw 变化时，
    才应显式传入非零 tolerance；此时返回区间内的最佳 stability margin。
    """
    start_pose = torch.as_tensor(start_pose, dtype=torch.float32).flatten()
    goal_pose = torch.as_tensor(goal_pose, dtype=torch.float32).flatten()
    if start_pose.numel() < 3 or goal_pose.numel() < 3:
        raise ValueError("start_pose 和 goal_pose 必须至少包含 (x,y,yaw)")

    _, _, yaw_bins = map_info["size"]
    yaw_origin = float(map_info["origin"][2])
    device = torch.as_tensor(stability_cost_map).device

    def best_margin(pose, tolerance):
        candidates = _yaw_candidates_for_interval(
            float(pose[2]),
            tolerance,
            yaw_origin,
            yaw_bins,
        )
        yaws = torch.tensor(candidates, dtype=torch.float32, device=device)
        xy = pose[:2].to(device).view(1, 1, 2).repeat(1, len(candidates), 1)
        sampled = _sample_cost_map_at_xy_yaw(
            xy,
            yaws.view(1, -1),
            stability_cost_map,
            map_info,
            device,
        )[0]
        return sampled.max().detach()

    start_best = best_margin(start_pose, start_yaw_tolerance_rad)
    goal_best = best_margin(goal_pose, goal_yaw_tolerance_rad)
    threshold = float(d_safe) - float(constraint_epsilon)
    start_feasible = bool(torch.isfinite(start_best) & (start_best > threshold))
    goal_feasible = bool(torch.isfinite(goal_best) & (goal_best > threshold))
    return {
        "feasible": start_feasible and goal_feasible,
        "start_feasible": start_feasible,
        "goal_feasible": goal_feasible,
        "start_best_stability_margin": float(start_best),
        "goal_best_stability_margin": float(goal_best),
        "required_stability_margin": float(d_safe),
        "start_yaw_tolerance_rad": float(start_yaw_tolerance_rad),
        "goal_yaw_tolerance_rad": float(goal_yaw_tolerance_rad),
    }


def _sample_mask(traj_xy, mask, map_info, *, mode="bilinear"):
    """沿轨迹可微采样二维可通行 mask（1=允许，0=禁止）。"""
    if mode not in {"bilinear", "nearest"}:
        raise ValueError(f"unsupported mask sampling mode: {mode!r}")
    mask = torch.as_tensor(
        mask, dtype=traj_xy.dtype, device=traj_xy.device
    )
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError(
            f"mask must have shape (H,W) or (B,H,W), got {tuple(mask.shape)}"
        )
    batch_size = traj_xy.shape[0]
    if mask.shape[0] == 1:
        mask = mask.expand(batch_size, -1, -1)
    elif mask.shape[0] != batch_size:
        if batch_size % mask.shape[0] != 0:
            raise ValueError("mask batch cannot be aligned to trajectories")
        mask = mask.repeat_interleave(batch_size // mask.shape[0], dim=0)

    origin = map_info['origin']
    resolution = float(map_info['resolution'])
    width, height, _ = map_info['size']
    expected_shape = (int(height), int(width))
    if tuple(mask.shape[-2:]) != expected_shape:
        raise ValueError(
            "mask spatial shape must match map_info size (height,width): "
            f"expected {expected_shape}, got {tuple(mask.shape[-2:])}"
        )
    # Keep this distance field on the same spatial contract as the stability
    # ESDF: origin is the lower map boundary and array entries are cell centers.
    x_idx = (traj_xy[..., 0] - float(origin[0])) / resolution - 0.5
    y_idx = (traj_xy[..., 1] - float(origin[1])) / resolution - 0.5
    grid = torch.stack(
        [
            (x_idx / max(width - 1, 1)) * 2.0 - 1.0,
            (y_idx / max(height - 1, 1)) * 2.0 - 1.0,
        ],
        dim=-1,
    ).unsqueeze(2)
    values = F.grid_sample(
        mask.unsqueeze(1),
        grid,
        mode=mode,
        # 地图外边界由 box 项唯一处理；mask 场只描述地图内部禁区。
        padding_mode='border',
        align_corners=True,
    )
    return values[:, 0, :, 0]


def _interpolate_segment_points(traj_xy, *, spacing_m):
    """Return differentiable interior samples for each trajectory segment."""
    if traj_xy.ndim != 3 or traj_xy.shape[-1] != 2:
        raise ValueError(
            f"traj_xy must have shape (B,N,2), got {tuple(traj_xy.shape)}"
        )
    if float(spacing_m) <= 0.0:
        raise ValueError("spacing_m must be positive")
    batch_size, num_points, _ = traj_xy.shape
    if num_points < 2:
        return traj_xy.new_empty((batch_size, 0, 2))

    segment_length = torch.linalg.vector_norm(
        traj_xy[:, 1:] - traj_xy[:, :-1],
        dim=-1,
    )
    max_intervals = max(
        1,
        int(
            torch.ceil(
                segment_length.detach().amax() / float(spacing_m)
            ).item()
        ),
    )
    if max_intervals <= 1:
        return traj_xy.new_empty((batch_size, 0, 2))

    fractions = torch.arange(
        1,
        max_intervals,
        dtype=traj_xy.dtype,
        device=traj_xy.device,
    ) / float(max_intervals)
    points = (
        traj_xy[:, :-1, None, :]
        + fractions[None, None, :, None]
        * (traj_xy[:, 1:, None, :] - traj_xy[:, :-1, None, :])
    )
    return points.reshape(batch_size, -1, 2)


def _sample_mask_on_segments(
    traj_xy,
    mask,
    map_info,
    *,
    spacing_m,
    mode="bilinear",
):
    """Sample a mask field between consecutive trajectory points."""
    segment_points = _interpolate_segment_points(
        traj_xy,
        spacing_m=spacing_m,
    )
    if segment_points.shape[1] == 0:
        return segment_points.new_empty(segment_points.shape[:2])
    return _sample_mask(
        segment_points,
        mask,
        map_info,
        mode=mode,
    )


def _safe_map_bounds(map_info, boundary_safe_pixels):
    """Return symmetric physical map bounds after a pixel-sized inset."""
    resolution = float(map_info["resolution"])
    width, height, _ = map_info["size"]
    if resolution <= 0.0:
        raise ValueError("map resolution must be positive")
    if float(boundary_safe_pixels) < 0.0:
        raise ValueError("boundary_safe_pixels cannot be negative")

    x_lower = float(map_info["origin"][0])
    y_lower = float(map_info["origin"][1])
    x_upper = x_lower + width * resolution
    y_upper = y_lower + height * resolution
    if "bounds" in map_info:
        bounds = tuple(map(float, map_info["bounds"]))
        expected = (x_lower, x_upper, y_lower, y_upper)
        if len(bounds) != 4 or any(
            not math.isclose(actual, wanted, abs_tol=1e-6)
            for actual, wanted in zip(bounds, expected)
        ):
            raise ValueError(
                "map bounds are inconsistent with origin, size, and resolution"
            )

    inset = float(boundary_safe_pixels) * resolution
    x_min, x_max = x_lower + inset, x_upper - inset
    y_min, y_max = y_lower + inset, y_upper - inset
    if x_min > x_max or y_min > y_max:
        raise ValueError("boundary inset leaves no valid map interior")
    return x_min, x_max, y_min, y_max


def _box_signed_distance_at_xy(traj_xy, map_info, boundary_safe_pixels):
    """Return physical signed distance to the inset rectangular map box."""
    x_min, x_max, y_min, y_max = _safe_map_bounds(
        map_info,
        boundary_safe_pixels,
    )
    x = traj_xy[..., 0]
    y = traj_xy[..., 1]
    return torch.stack(
        [
            x - x_min,
            x_max - x,
            y - y_min,
            y_max - y,
        ],
        dim=-1,
    ).amin(dim=-1)


def build_forbidden_distance_map(mask, map_info, device=None):
    """计算禁区内部的无符号深度，仅保留给旧实验兼容使用。

    二值 mask 在禁区内部梯度为零，单独采样它无法把深处轨迹推出障碍物。
    当前 Stage 2 主线改用 :func:`build_signed_mask_distance_map`，不会调用本
    函数。
    """
    from scipy.ndimage import distance_transform_edt

    mask = torch.as_tensor(mask, dtype=torch.float32)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError(
            "mask 必须为 (H,W) 或 (B,H,W)，"
            f"实际为 {tuple(mask.shape)}"
        )
    distances = [
        distance_transform_edt(sample.detach().cpu().numpy() <= 0.5)
        * float(map_info["resolution"])
        for sample in mask
    ]
    return torch.as_tensor(
        np.stack(distances),
        dtype=torch.float32,
        device=device or mask.device,
    )


def build_signed_mask_distance_map(mask, map_info, device=None):
    """构造带符号的配置空间 mask 距离场。

    符号约定固定为：

    - ``d_mask > 0``：可通行区域；
    - ``d_mask < 0``：mask 禁区；
    - 最小化基于 ``-d_mask`` 的惩罚会推动轨迹令 ``d_mask`` 增大。

    输入必须已经是车辆 footprint 腐蚀后的唯一配置空间 mask；本函数不再
    做二次腐蚀。
    """
    from scipy.ndimage import distance_transform_edt

    mask = torch.as_tensor(mask, dtype=torch.float32)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError(
            "mask 必须为 (H,W) 或 (B,H,W)，"
            f"实际为 {tuple(mask.shape)}"
        )
    resolution = float(map_info["resolution"])
    width, height, _ = map_info["size"]
    expected_shape = (int(height), int(width))
    if tuple(mask.shape[-2:]) != expected_shape:
        raise ValueError(
            "mask spatial shape must match map_info size (height,width): "
            f"expected {expected_shape}, got {tuple(mask.shape[-2:])}"
        )
    large_distance = resolution * math.hypot(width, height)
    signed_distances = []
    for sample in mask:
        allowed = sample.detach().cpu().numpy() > 0.5
        if allowed.all():
            # 完整地图没有内部 mask 障碍。使用常数场，确保 mask cost 及其
            # 空间梯度严格为零；矩形外边界只由 box 项处理。
            signed_distances.append(
                np.full(allowed.shape, large_distance, dtype=np.float32)
            )
            continue
        if not allowed.any():
            signed_distances.append(
                np.full(allowed.shape, -large_distance, dtype=np.float32)
            )
            continue
        distance_inside_allowed = distance_transform_edt(allowed)
        distance_inside_forbidden = distance_transform_edt(~allowed)
        signed = (
            distance_inside_allowed - distance_inside_forbidden
        ) * resolution
        # 完全对称障碍的 medial axis 上，纯 EDT 可能形成离散平台而给出零
        # 梯度。仅在禁区内部加入远小于一个像素距离的确定性斜率来打破并列；
        # 它不改变正负类别，也不参与完整地图。
        row_index, col_index = np.indices(allowed.shape)
        centered_ramp = (
            col_index
            + 0.61803398875 * row_index
            - 0.5 * (allowed.shape[1] + 0.61803398875 * allowed.shape[0])
        )
        signed = np.where(
            allowed,
            signed,
            signed
            + SAFETY_COST_CONFIG.mask_medial_axis_tiebreak_per_pixel
            * resolution
            * centered_ramp,
        )
        signed_distances.append(signed)
    return torch.as_tensor(
        np.stack(signed_distances),
        dtype=torch.float32,
        device=device or mask.device,
    )


def _poses_for_batch(pose, batch_size, dtype, device, name):
    """Align physical poses with candidate trajectories in condition-major order."""
    pose = torch.as_tensor(pose, dtype=dtype, device=device)
    if pose.ndim == 1:
        pose = pose.unsqueeze(0)
    if pose.ndim != 2 or pose.shape[1] < 3:
        raise ValueError(f"{name} must have shape (3,) or (B,3), got {tuple(pose.shape)}")

    if pose.shape[0] == batch_size:
        return pose
    if pose.shape[0] == 1:
        return pose.expand(batch_size, -1)
    if batch_size % pose.shape[0] == 0:
        return pose.repeat_interleave(batch_size // pose.shape[0], dim=0)
    raise ValueError(
        f"{name} batch ({pose.shape[0]}) cannot be aligned with trajectory batch "
        f"({batch_size})"
    )
