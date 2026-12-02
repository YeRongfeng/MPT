"""Hard validity for a native forward curve, evaluated in physical world coordinates."""

import numpy as np
import torch

from baselines.common import wrap_angle
from path_meanflow.physics.auditor import trajectory_validity_metrics
from path_meanflow.config import MAP_CONFIG


def audit_native_samples(xy, first, second, body_yaw, arc_length, start, goal,
                         stability_field, center_mask, curvature_limit, *, dense_abs_curvature=None):
    """Audit a forward curve using actual derivatives, arc lengths and optional native dense curvature.

    Include segment boundaries, supplying both one-sided derivatives at genuine corners.
    Arc lengths are cumulative metres. Body yaw is independent of the tangent when available.
    """
    xy, first, second, body_yaw, arc_length, start, goal = [
        np.asarray(a, dtype=float) for a in (xy, first, second, body_yaw, arc_length, start, goal)]
    speed = np.linalg.norm(first, axis=1)
    regular = bool((speed > 1e-10).all())
    tangent = np.arctan2(first[:, 1], first[:, 0])
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    curvature = np.abs(cross) / np.maximum(speed, 1e-10)**3
    audit = curvature if dense_abs_curvature is None else np.r_[curvature, np.abs(dense_abs_curvature)]
    def batch(a):
        return torch.as_tensor(a, dtype=torch.float32).unsqueeze(0)

    metrics = trajectory_validity_metrics(
        batch(xy), torch.as_tensor(stability_field, dtype=torch.float32), MAP_CONFIG.cost_map_info(),
        analytic_yaw=batch(body_yaw), analytic_curvature=batch(curvature),
        analytic_curvature_audit=batch(audit), mask=torch.as_tensor(center_mask, dtype=torch.float32),
        start_pose=batch(start), goal_pose=batch(goal), endpoint_tangent_yaw=batch(tangent[[0, -1]]),
        curvature_limit=curvature_limit)
    alignment = np.abs(wrap_angle(tangent - body_yaw))
    # Under a curvature bound K, total tangent rotation over ds cannot exceed K*ds.
    ds = np.diff(arc_length)
    if np.any(ds < 0):
        raise ValueError("arc lengths must be nondecreasing")
    rotation = np.abs(wrap_angle(np.diff(tangent)))
    # Applies to native tangents on both sides of a corner, including equal-s entries.
    angular_excess = float(np.max(rotation - curvature_limit * ds))
    # Pure analytic forward primitives in these fixtures have coincident body and tangent yaw.
    # A native system with independent body yaw needs its documented alignment tolerance.
    forward = bool(np.max(alignment) <= 1e-5)
    result = {
        'endpoint_position_ok': bool(metrics['endpoint_position_ok'].item()),
        'endpoint_yaw_ok': bool(metrics['endpoint_yaw_ok'].item()),
        'forward_alignment_ok': forward, 'regular_ok': regular,
        'curvature_ok': bool(metrics['curvature_ok'].item() and angular_excess <= 1e-5),
        'forbidden_ok': bool(metrics['forbidden_region_ok'].item()),
        'stability_ok': bool(metrics['stability_ok'].item()),
        'finite_ok': bool(metrics['finite_ok'].item() and np.isfinite(first).all() and np.isfinite(second).all()),
    }
    result['joint_ok'] = all(result.values())
    result.update(
        max_curvature_m_inv=float(metrics['max_curvature'].item()),
        min_stability_esdf=float(metrics['min_stability_margin'].item()),
        min_forbidden_clearance_m=float(metrics['composite_clearance_min'].item()),
        max_endpoint_position_error_m=max(metrics['start_position_error_m'].item(), metrics['goal_position_error_m'].item()),
        max_endpoint_tangent_error_rad=max(metrics['start_tangent_yaw_error'].item(), metrics['goal_tangent_yaw_error'].item()),
        max_body_tangent_error_rad=float(np.max(alignment)),
        max_angular_excess_rad=max(0., angular_excess),
    )
    return result
