"""Fit sampled demonstrations to the boundary-constrained coordinates."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from path_meanflow.config import SAFETY_COST_CONFIG


@dataclass(frozen=True)
class PathCoordinateFitDiagnostics:
    chord_length: float
    path_length: float
    endpoint_slope: float
    control_reconstruction_rmse: float
    max_curvature: float
    curvature_feasible: bool
    smoothness_weight: float
    minimum_candidate_max_curvature: float
    minimum_curvature_smoothness_weight: float


def _polyline_sample(
    points: np.ndarray,
    parameters: np.ndarray,
) -> tuple[np.ndarray, float]:
    points = np.asarray(points, dtype=np.float64)
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment)])
    length = float(cumulative[-1])
    if length <= 1e-10:
        raise ValueError("Demonstration path length is degenerate")
    normalized = cumulative / length
    parameters = np.asarray(parameters, dtype=np.float64)
    sampled = np.stack(
        [
            np.interp(parameters, normalized, points[:, axis])
            for axis in range(2)
        ],
        axis=1,
    )
    return sampled, length


def canonical_parameter_map(
    t: np.ndarray,
    endpoint_slope: float,
) -> np.ndarray:
    """Fixed monotone quintic map for canonical path parameterization."""
    t = np.asarray(t, dtype=np.float64)
    slope = float(endpoint_slope)
    if not 0.0 < slope <= 1.0 + 1e-9:
        raise ValueError(f"endpoint_slope must lie in (0,1], got {slope}")
    slope = min(slope, 1.0)
    smoothstep = 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5
    result = slope * t + (1.0 - slope) * smoothstep
    if np.any(np.diff(result) <= 0.0):
        raise AssertionError(
            "Canonical quintic parameter map must be strictly monotone"
        )
    return result


def fit_demonstration(
    representation,
    trajectory: np.ndarray,
    *,
    curvature_limit: float | None = None,
) -> tuple[torch.Tensor, PathCoordinateFitDiagnostics]:
    """Encode one demonstration into curvature-audited 44-D coordinates.

    The four boundary controls remain fixed, so every candidate preserves
    the exact endpoint positions and yaws of this representation.  A plain
    position-only least-squares fit can nevertheless create large second
    derivatives while retaining millimetre-scale position RMSE.  We keep
    that fit when it is feasible; otherwise we deterministically try a
    frozen ladder of second-difference regularizers and choose the
    feasible candidate with the smallest position RMSE.  If the ladder
    finds no feasible candidate, the original position-only fit is
    returned and explicitly marked infeasible in the diagnostics.  The
    caller can therefore report the unresolved sample without silently
    deleting it or inventing a projected target.
    """
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[0] < 3:
        raise ValueError("trajectory must have shape (N,>=2), N>=3")
    points = trajectory[:, :2]
    fit_t = np.linspace(0.0, 1.0, representation.fit_points)
    _, path_length = _polyline_sample(points, fit_t)
    start = points[0]
    goal = points[-1]
    chord = goal - start
    chord_length = float(np.linalg.norm(chord))
    if chord_length <= 1e-8:
        raise ValueError("Start and goal positions must differ")
    theta = math.atan2(chord[1], chord[0])
    if trajectory.shape[1] >= 3:
        start_yaw = float(trajectory[0, 2])
        goal_yaw = float(trajectory[-1, 2])
    else:
        first = points[1] - points[0]
        last = points[-1] - points[-2]
        start_yaw = math.atan2(first[1], first[0])
        goal_yaw = math.atan2(last[1], last[0])
    endpoint_slope = chord_length / path_length
    warped = canonical_parameter_map(fit_t, endpoint_slope)
    physical_target, _ = _polyline_sample(points, warped)
    cosine = math.cos(theta)
    sine = math.sin(theta)
    relative = physical_target - start
    canonical_target = np.stack(
        [
            (cosine * relative[:, 0] + sine * relative[:, 1])
            / chord_length,
            (-sine * relative[:, 0] + cosine * relative[:, 1])
            / chord_length,
        ],
        axis=1,
    )
    start_direction = np.array(
        [math.cos(start_yaw - theta), math.sin(start_yaw - theta)]
    )
    goal_direction = np.array(
        [math.cos(goal_yaw - theta), math.sin(goal_yaw - theta)]
    )
    fixed = np.stack(
        [
            np.zeros(2),
            start_direction / representation.beta,
            np.array([1.0, 0.0]) - goal_direction / representation.beta,
            np.array([1.0, 0.0]),
        ]
    )
    fixed_indices = np.asarray([0, 1, 24, 25], dtype=np.int64)
    free_indices = np.arange(2, 24, dtype=np.int64)
    fit_basis = representation.fit_basis.detach().cpu().numpy()
    fixed_basis = fit_basis[:, fixed_indices]
    interior_basis = fit_basis[:, free_indices]
    target_without_boundary = canonical_target - fixed_basis @ fixed

    second_difference = np.zeros((24, 26), dtype=np.float64)
    for index in range(24):
        second_difference[index, index : index + 3] = (1.0, -2.0, 1.0)
    smooth_free = second_difference[:, free_indices]
    smooth_fixed = second_difference[:, fixed_indices]
    fixed_smoothness = smooth_fixed @ fixed

    curvature_limit = float(
        SAFETY_COST_CONFIG.curvature_limit
        if curvature_limit is None else curvature_limit
    )
    if curvature_limit <= 0.0:
        raise ValueError("curvature_limit must be positive")
    curvature_epsilon = float(
        SAFETY_COST_CONFIG.hard_constraint_epsilon
    )
    training_start_pose = torch.tensor(
        [[start[0], start[1], start_yaw]], dtype=torch.float32
    )
    training_goal_pose = torch.tensor(
        [[goal[0], goal[1], goal_yaw]], dtype=torch.float32
    )
    start_direction_tensor = torch.as_tensor(
        start_direction, dtype=representation.source_factor.dtype
    ).unsqueeze(0)
    goal_direction_tensor = torch.as_tensor(
        goal_direction, dtype=representation.source_factor.dtype
    ).unsqueeze(0)

    def solve_candidate(smoothness_weight: float):
        weight = float(smoothness_weight)
        if weight == 0.0:
            free = np.linalg.lstsq(
                interior_basis,
                target_without_boundary,
                rcond=None,
            )[0]
        else:
            scale = math.sqrt(weight)
            augmented_basis = np.concatenate(
                [interior_basis, scale * smooth_free], axis=0
            )
            augmented_target = np.concatenate(
                [
                    target_without_boundary,
                    -scale * fixed_smoothness,
                ],
                axis=0,
            )
            free = np.linalg.lstsq(
                augmented_basis,
                augmented_target,
                rcond=None,
            )[0]
        candidate_controls = np.zeros((26, 2), dtype=np.float64)
        candidate_controls[fixed_indices] = fixed
        candidate_controls[free_indices] = free
        reconstructed = fit_basis @ candidate_controls
        reconstruction_rmse = float(
            np.sqrt(
                np.mean(np.square(reconstructed - canonical_target))
            )
            * chord_length
        )
        control_tensor = torch.as_tensor(
            candidate_controls, dtype=representation.source_factor.dtype
        ).unsqueeze(0)
        # The actual Stage-1 target is float32.  Candidate admission must
        # audit that encoded-and-quantized state after the float32 decoder
        # round trip, rather than the pre-encoding float64 controls.
        training_state = representation.encode_canonical_controls(
            control_tensor,
            start_direction_tensor,
            goal_direction_tensor,
        ).to(torch.float32)
        with torch.no_grad():
            max_curvature = float(
                representation.audit_curvature(
                    training_state,
                    training_start_pose,
                    training_goal_pose,
                ).amax()
            )
        return {
            "controls": candidate_controls,
            "training_state": training_state[0].clone(),
            "reconstruction_rmse": reconstruction_rmse,
            "max_curvature": max_curvature,
            "curvature_feasible": bool(
                np.isfinite(max_curvature)
                and max_curvature <= curvature_limit + curvature_epsilon
            ),
            "smoothness_weight": weight,
        }

    candidates = [solve_candidate(0.0)]
    if not candidates[0]["curvature_feasible"]:
        candidates.extend(
            solve_candidate(weight)
            for weight in representation.demonstration_fit_smoothness_weights[1:]
        )
    feasible_candidates = [
        candidate
        for candidate in candidates
        if candidate["curvature_feasible"]
    ]
    if feasible_candidates:
        selected = min(
            feasible_candidates,
            key=lambda candidate: (
                candidate["reconstruction_rmse"],
                candidate["smoothness_weight"],
            ),
        )
    else:
        selected = candidates[0]
    finite_candidates = [
        candidate
        for candidate in candidates
        if np.isfinite(candidate["max_curvature"])
    ]
    minimum_curvature_candidate = (
        min(
            finite_candidates,
            key=lambda candidate: (
                candidate["max_curvature"],
                candidate["reconstruction_rmse"],
                candidate["smoothness_weight"],
            ),
        )
        if finite_candidates
        else candidates[0]
    )
    state = selected["training_state"]
    return state, PathCoordinateFitDiagnostics(
        chord_length=chord_length,
        path_length=path_length,
        endpoint_slope=endpoint_slope,
        control_reconstruction_rmse=selected[
            "reconstruction_rmse"
        ],
        max_curvature=selected["max_curvature"],
        curvature_feasible=selected["curvature_feasible"],
        smoothness_weight=selected["smoothness_weight"],
        minimum_candidate_max_curvature=minimum_curvature_candidate[
            "max_curvature"
        ],
        minimum_curvature_smoothness_weight=minimum_curvature_candidate[
            "smoothness_weight"
        ],
    )
