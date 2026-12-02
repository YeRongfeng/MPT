"""Encode pose conditions and transform decoded path geometry."""

import torch

from .canonical import decanonicalize_trajectory


def normalize_poses(start_pose, goal_pose, coordinate_scale, device):
    """将物理位姿 ``(x,y,yaw)`` 转成模型条件 ``(x,y,cos,sin)``。"""
    start_pose = torch.as_tensor(start_pose, dtype=torch.float32, device=device)
    goal_pose = torch.as_tensor(goal_pose, dtype=torch.float32, device=device)
    if start_pose.ndim == 1:
        start_pose = start_pose.unsqueeze(0)
    if goal_pose.ndim == 1:
        goal_pose = goal_pose.unsqueeze(0)

    start = torch.zeros(start_pose.shape[0], 4, device=device)
    goal = torch.zeros(goal_pose.shape[0], 4, device=device)
    start[:, :2] = start_pose[:, :2] / float(coordinate_scale)
    goal[:, :2] = goal_pose[:, :2] / float(coordinate_scale)
    start[:, 2:] = torch.stack(
        [torch.cos(start_pose[:, 2]), torch.sin(start_pose[:, 2])], dim=-1
    )
    goal[:, 2:] = torch.stack(
        [torch.cos(goal_pose[:, 2]), torch.sin(goal_pose[:, 2])], dim=-1
    )
    return start, goal


def decanonicalize_geometry(geometry, physical_start, physical_goal):
    """Map model geometry back to the original physical frame for stability."""
    position = geometry["position"]
    yaw = geometry["yaw"]
    pose = torch.cat((position, yaw.unsqueeze(-1)), dim=-1)
    physical_pose = decanonicalize_trajectory(
        pose, physical_start, physical_goal
    )
    theta = torch.atan2(
        physical_goal[..., 1] - physical_start[..., 1],
        physical_goal[..., 0] - physical_start[..., 0],
    )
    cos_theta = torch.cos(theta).unsqueeze(-1)
    sin_theta = torch.sin(theta).unsqueeze(-1)

    def rotate_vectors(value):
        x, y = value[..., 0], value[..., 1]
        return torch.stack(
            (cos_theta * x - sin_theta * y, cos_theta * y + sin_theta * x),
            dim=-1,
        )

    result = dict(geometry)
    result["position"] = physical_pose[..., :2]
    result["yaw"] = physical_pose[..., 2]
    for key in ("first_derivative", "second_derivative"):
        if key in geometry:
            result[key] = rotate_vectors(geometry[key])
    return result
