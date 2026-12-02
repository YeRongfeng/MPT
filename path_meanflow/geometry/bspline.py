"""
B样条拟合和重建工具类
提供基于最小二乘法的B样条拟合和重建功能
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.interpolate import BSpline


def cubic_curvature_extrema(controls, knots):
    """Return parameters covering every curvature peak of a regular planar cubic spline.

    On each span, A = cross(velocity, acceleration) and S = velocity squared.
    Interior extrema of signed curvature satisfy 2 A' S - 3 A S' = 0. Breaks
    must also be tested since the derivative of curvature can jump there.
    """
    from numpy.polynomial import polynomial as poly

    xy = np.asarray(controls, dtype=np.float64)
    curve = BSpline(knots, xy - xy[0], 3)
    velocity = curve.derivative()
    edges = np.unique(knots)
    edge_velocity = velocity(edges)
    mid_velocity = velocity((edges[:-1] + edges[1:]) / 2)
    candidates = list(edges)
    for i, width in enumerate(np.diff(edges)):
        # Write v = c + bz + az² in local span coordinates z in [0,1].
        c, end = edge_velocity[i:i + 2]
        a = 2 * (end + c - 2 * mid_velocity[i])
        b = end - c - a
        turn = [np.cross(c, b), 2 * np.cross(c, a), np.cross(b, a)]
        squared_speed = [c @ c, 2 * (c @ b), b @ b + 2 * (c @ a), 2 * (b @ a), a @ a]
        speed_derivative = poly.polyder(squared_speed)
        stationary = poly.polysub(2 * poly.polymul(poly.polyder(turn), squared_speed),
                                  3 * poly.polymul(turn, speed_derivative))
        # Speed minima also expose a stationary point of the path itself.
        for coefficients in (stationary, speed_derivative):
            roots = poly.polyroots(coefficients)
            inside = (abs(roots.imag) < 1e-8) & (roots.real > 0) & (roots.real < 1)
            candidates.extend(edges[i] + width * roots.real[inside])
    parameters = np.unique(candidates)
    v, acc = velocity(parameters), curve.derivative(2)(parameters)
    speed = np.linalg.norm(v, axis=1)
    curvature = np.full(len(parameters), np.inf)
    np.divide(np.abs(v[:, 0]*acc[:, 1] - v[:, 1]*acc[:, 0]), speed**3,
              out=curvature, where=speed > 1e-12)
    return parameters, curvature


# ==========================================
# 核心：基于矩阵的B样条拟合（最小二乘）
# ==========================================

def create_bspline_basis_matrix(num_traj_points, num_control_points, degree=3):
    """
    创建B样条基函数矩阵

    Args:
        num_traj_points: 轨迹点数量
        num_control_points: 控制点数量
        degree: B样条阶数（默认3次）

    Returns:
        basis_matrix: (num_traj_points, num_control_points) - 基函数矩阵
        knot_vector: 节点向量
    """
    # 创建clamped均匀节点向量
    k = degree
    n = num_control_points
    kv = np.zeros(n + k + 1)
    num_internal = n + k + 1 - 2 * (k + 1)
    if num_internal > 0:
        kv[k+1:n] = np.linspace(0, 1, num_internal + 2)[1:-1]
    kv[n:] = 1.0

    # 均匀采样参数u
    u_vec = np.linspace(0, 1, num_traj_points)

    # 计算基函数矩阵
    basis_matrix = np.zeros((num_traj_points, num_control_points))
    for i in range(num_control_points):
        c = np.zeros(num_control_points)
        c[i] = 1.0
        spl = BSpline(kv, c, k)
        basis_matrix[:, i] = spl(u_vec)

    return basis_matrix, kv


def create_bspline_geometry_matrices(
    num_traj_points,
    num_control_points,
    degree=3,
):
    """创建 B-spline 的位置、一阶导数和二阶导数基矩阵。"""
    if degree < 2:
        raise ValueError("analytic curvature requires a B-spline degree >= 2")

    basis_matrix, knot_vector = create_bspline_basis_matrix(
        num_traj_points,
        num_control_points,
        degree,
    )
    parameters = np.linspace(0.0, 1.0, num_traj_points)
    first_matrix = np.empty_like(basis_matrix)
    second_matrix = np.empty_like(basis_matrix)

    for index in range(num_control_points):
        coefficients = np.zeros(num_control_points)
        coefficients[index] = 1.0
        spline = BSpline(knot_vector, coefficients, degree)
        first_matrix[:, index] = spline.derivative(1)(parameters)
        second_matrix[:, index] = spline.derivative(2)(parameters)

    return basis_matrix, first_matrix, second_matrix, knot_vector


def fit_bspline_least_squares(trajectory, num_control_points=20, degree=3):
    """
    使用最小二乘法拟合B样条控制点

    核心思想：
        P = M @ C  (轨迹点 = 基函数矩阵 @ 控制点)
        最小化 ||P - M @ C||^2
        解: C = (M^T @ M)^-1 @ M^T @ P  (伪逆)

    Args:
        trajectory: (N, 2) 轨迹点数组
        num_control_points: 控制点数量
        degree: B样条阶数（默认3次）

    Returns:
        control_points: (num_control_points, 2) 控制点数组
        basis_matrix: 基函数矩阵（用于重建）
        knot_vector: 节点向量
    """
    N, D = trajectory.shape

    # 1. 创建基函数矩阵
    M, kv = create_bspline_basis_matrix(N, num_control_points, degree)

    # 2. 最小二乘求解: C = (M^T M)^-1 M^T P
    # 使用numpy的lstsq更稳定
    control_points = np.linalg.lstsq(M, trajectory, rcond=None)[0]

    return control_points, M, kv


def reconstruct_from_control_points(control_points, num_output_points, degree=3):
    """
    从控制点重建密集轨迹

    Args:
        control_points: (num_control_points, 2) 控制点数组
        num_output_points: 输出轨迹点数量
        degree: B样条阶数（默认3次）

    Returns:
        trajectory: (num_output_points, 2) 重建的轨迹点
    """
    num_cp = len(control_points)

    # 创建基函数矩阵
    M, _ = create_bspline_basis_matrix(num_output_points, num_cp, degree)

    # 重建轨迹: P = M @ C
    trajectory = M @ control_points

    return trajectory


def reconstruct_from_basis_matrix(control_points, basis_matrix):
    """
    从控制点和预计算的基函数矩阵重建轨迹（更高效）

    Args:
        control_points: (num_control_points, 2)
        basis_matrix: (num_traj_points, num_control_points)

    Returns:
        trajectory: (num_traj_points, 2)
    """
    return basis_matrix @ control_points


# ==========================================
# PyTorch可微版本
# ==========================================

class DifferentiableBSpline(nn.Module):
    """可微的B样条层（支持梯度回传）"""

    def __init__(self, num_control_points=20, num_output_points=100, degree=3):
        """
        Args:
            num_control_points: 控制点数量
            num_output_points: 输出轨迹点数量
            degree: B样条阶数
        """
        super().__init__()
        self.num_cp = num_control_points
        self.num_out = num_output_points
        self.degree = degree

        # 预计算基函数矩阵
        (
            basis_matrix,
            first_basis_matrix,
            second_basis_matrix,
            _,
        ) = create_bspline_geometry_matrices(
            num_output_points,
            num_control_points,
            degree,
        )
        self.register_buffer('basis_matrix', torch.tensor(basis_matrix, dtype=torch.float32))
        # Derivative matrices are deterministic helpers, not learned state.
        # persistent=False keeps existing checkpoints that contain this layer
        # backward-compatible.
        self.register_buffer(
            'first_basis_matrix',
            torch.tensor(first_basis_matrix, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            'second_basis_matrix',
            torch.tensor(second_basis_matrix, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, control_points):
        """
        前向传播

        Args:
            control_points: (Batch, Num_CP, 2) 控制点张量

        Returns:
            trajectory: (Batch, Num_Out, 2) 轨迹张量
        """
        # P = M @ C
        traj = torch.einsum('ij,bjk->bik', self.basis_matrix, control_points)
        return traj

    def evaluate_geometry(self, control_points):
        """返回位置及解析 B-spline 导数、切向 yaw 和绝对曲率。"""
        position = self(control_points)
        first = torch.einsum(
            'ij,bjk->bik',
            self.first_basis_matrix,
            control_points,
        )
        second = torch.einsum(
            'ij,bjk->bik',
            self.second_basis_matrix,
            control_points,
        )
        speed = torch.linalg.vector_norm(first, dim=-1)
        yaw = torch.atan2(first[..., 1], first[..., 0])
        cross = (
            first[..., 0] * second[..., 1]
            - first[..., 1] * second[..., 0]
        )
        curvature = torch.abs(cross) / speed.clamp_min(1e-10).pow(3)
        return {
            'position': position,
            'first_derivative': first,
            'second_derivative': second,
            'speed': speed,
            'yaw': yaw,
            'curvature': curvature,
        }
