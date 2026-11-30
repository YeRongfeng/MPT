"""Stage-1 ingestion of the new Scout generation protocol.

This is not a Stage-2 physical cost or an execution-safety certification.
Stored controls are reused without refitting. Their numerical whitening basis
depends on the generator's quadrature size and must be transferred to the
production decoder's fixed basis before training.
"""
from functools import lru_cache
import json

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from geometry.scout import SCOUT_GEOMETRY
from geometry.scout_generation import CONTRACT, CONTRACT_ID, MODEL_CONTRACT
from boundary_constrained_path import FirstOrderBoundaryConstrainedBSpline, _basis_derivatives
from map_config import DENSE_TRAJECTORY_POINTS


SCOUT_DEMO_TARGET_SEMANTICS = "scout_saved_controls_reencoded_fixed200_no_refit_v2"


@lru_cache(maxsize=1)
def scout_mask_radius_meters():
    """Conservative visibility envelope, not a physical collision cost.

    A sphere about base_link covers every collision AABB at every attitude.
    Its horizontal projection is a circle; this deliberately over-approximates
    the body and must not be described as the exact yaw-dependent footprint.
    """
    model = json.loads(MODEL_CONTRACT.read_text())
    radius = 0.
    for volume in model["collision_volumes_base_frame"]:
        if volume["zero_volume_placeholder"]:
            continue
        extent = np.maximum(np.abs(volume["aabb_base_min_m"]),
                            np.abs(volume["aabb_base_max_m"]))
        radius = max(radius, float(np.linalg.norm(extent)))
    return radius


def scout_stage1_training_contract():
    return {
        "semantic_version": "scout_stage1_physical_normals_saved_controls_v2",
        "generation_contract": dict(CONTRACT),
        "scout_geometry": SCOUT_GEOMETRY.to_dict(),
        "demo_target_semantics": SCOUT_DEMO_TARGET_SEMANTICS,
        "visibility_mask_semantics": "conservative_3d_body_envelope_circle_v1",
        "visibility_radius_m": scout_mask_radius_meters(),
        "curvature_limit_m_inv": CONTRACT["curvature_limit_m_inv"],
        "decoder_quadrature_points": DENSE_TRAJECTORY_POINTS,
        "stage1_uses_physical_loss": False,
        "execution_safety_verified": False,
    }


def scout_map_known_mask(map_data):
    if map_data.get("generation_contract") != CONTRACT:
        raise ValueError("Scout generation contract differs from the current candidate")
    if map_data.get("normal_semantics") != CONTRACT["normal_semantics"]:
        raise ValueError("Scout requires physical upward normals, not legacy XY-negated normals")
    if map_data.get("scout_geometry") != SCOUT_GEOMETRY.to_dict():
        raise ValueError("Scout geometry differs from the shared vehicle model")
    tensor = np.asarray(map_data["tensor"])
    observed = np.asarray(map_data["observed_mask"], bool)
    valid = np.asarray(map_data["valid_mask"], bool)
    if observed.shape != tensor.shape[:2] or valid.shape != observed.shape:
        raise ValueError("Scout observed/valid masks must match the map")
    normals = tensor[..., 1:4]
    finite = np.isfinite(tensor).all(-1)
    if not finite.all() or np.any(valid & ((np.abs(np.linalg.norm(normals, axis=-1)-1) > 1e-3)
                                          | (normals[..., 2] < 0))):
        raise ValueError("Scout valid terrain requires finite unit upward physical normals")
    distance = (distance_transform_edt(~observed)*float(map_data["resolution"])
                if observed.any() else np.full(observed.shape, np.inf))
    return (valid & (distance <= CONTRACT["max_surface_interpolation_distance_m"]+1e-9)).astype(np.float32)


@lru_cache(maxsize=8)
def _source_representation(points):
    return FirstOrderBoundaryConstrainedBSpline(dense_points=points)


def generator_representation_points(path_data):
    raw = np.asarray(path_data['planner_dense_path'], dtype=np.float64)
    length = np.linalg.norm(np.diff(raw[:, :2], axis=0), axis=1).sum()
    return max(CONTRACT['curve_audit_min_points'],
               int(np.ceil(length/CONTRACT['path_audit_spacing_m']))*4+1)


@lru_cache(maxsize=8)
def _dense_basis(points):
    return _basis_derivatives(points)[:3]


def evaluate_scout_controls(controls, points=1001):
    """Sample an existing physical control polygon; never change its basis."""
    basis = [torch.as_tensor(b, dtype=controls.dtype, device=controls.device)
             for b in _dense_basis(points)]
    position, first, second = [torch.einsum('nc,bcd->bnd', b, controls) for b in basis]
    speed = torch.linalg.vector_norm(first, dim=-1)
    yaw = torch.atan2(first[..., 1], first[..., 0])
    cross = (first[..., 0]*second[..., 1]-first[..., 1]*second[..., 0]).abs()
    return {'control_points': controls, 'position': position, 'first_derivative': first,
            'second_derivative': second, 'speed': speed, 'yaw': yaw,
            'curvature': cross/speed.clamp_min(1e-10).pow(3)}


def scout_saved_target(path_data, representation):
    """Validate saved admission and decode the exact target, without a refit."""
    audit = path_data.get("generation_audit") or {}
    if (path_data.get("generation_contract") != CONTRACT_ID
            or audit.get("contract") != CONTRACT or audit.get("valid") is not True
            or (audit.get("raw") or {}).get("valid") is not True
            or (audit.get("training_curve") or {}).get("valid") is not True):
        raise ValueError("Scout path lacks a passing raw/target generation audit")
    path = np.asarray(path_data["path"], dtype=np.float32)
    start = np.asarray(audit["training_start_pose"], dtype=np.float32)
    goal = np.asarray(audit["training_goal_pose"], dtype=np.float32)
    for actual, required in ((path[0], start), (path[-1], goal)):
        yaw_error = abs(np.arctan2(np.sin(actual[2]-required[2]), np.cos(actual[2]-required[2])))
        if np.linalg.norm(actual[:2]-required[:2]) > 1e-5 or yaw_error > 1e-5:
            raise ValueError("Scout saved target endpoints differ from the path endpoints")
    state = torch.as_tensor(np.asarray(path_data["path_coordinates"]), dtype=torch.float32)
    if state.shape != (22, 2) or not bool(torch.isfinite(state).all()):
        raise ValueError("Scout saved path coordinates must be finite (22,2)")
    start_t, goal_t = torch.from_numpy(start), torch.from_numpy(goal)
    source_rep = _source_representation(generator_representation_points(path_data))
    with torch.no_grad():
        condition = source_rep._condition(start_t, goal_t, dtype=state.dtype, device=state.device)
        start_direction, goal_direction = condition[-2:]
        controls = source_rep.canonical_control_points(state.unsqueeze(0), start_direction, goal_direction)
        source_maximum = float(source_rep.audit_curvature(state, start_t, goal_t).max())
        state = representation.encode_canonical_controls(controls, start_direction, goal_direction)[0]
        representation.assert_endpoint_yaw(state, start_t, goal_t)
        maximum = float(representation.audit_curvature(state, start_t, goal_t).max())
    if not np.isfinite([maximum, source_maximum]).all() or max(maximum, source_maximum) > CONTRACT["curvature_limit_m_inv"]+1e-6:
        raise ValueError("Scout stored target exceeds the 1.6 curvature admission limit")
    return state, audit["fit"], maximum
