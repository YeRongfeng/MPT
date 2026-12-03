"""First-order boundary-constrained B-spline path representation.

It provides:

* standard-normal 22x2 (44-D) free path coordinates;
* affine decoding to 26 clamped cubic B-spline control points;
* deterministic canonical geometric path parameterization;
* analytic position, first derivative, second derivative, yaw, and curvature.

The source distribution is a First-Order Boundary-Projected Gaussian Path
Prior.  It is not described as a Brownian bridge or a conditional Gaussian
bridge in the production method.
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import torch
from scipy.interpolate import BSpline
from torch import nn

from path_meanflow.geometry.bspline import create_bspline_basis_matrix
from .demo_fit import fit_demonstration


# Keep the value stable: this is an on-disk compatibility token, not the
# publication-facing method name.  Renaming must not invalidate existing
# checkpoints that use the same mathematical representation.
PATH_REPRESENTATION_SEMANTIC_VERSION = (
    "boundary_constrained_path_44d"
)



def _basis_derivatives(
    samples: int,
    controls: int = 26,
    degree: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    basis, knots = create_bspline_basis_matrix(samples, controls, degree)
    parameter = np.linspace(0.0, 1.0, samples)
    first = np.empty_like(basis)
    second = np.empty_like(basis)
    for index in range(controls):
        coefficient = np.zeros(controls, dtype=np.float64)
        coefficient[index] = 1.0
        spline = BSpline(knots, coefficient, degree)
        first[:, index] = spline.derivative(1)(parameter)
        second[:, index] = spline.derivative(2)(parameter)
    return basis, first, second, knots


@lru_cache(maxsize=8)
def _derivative_grid(samples, controls, degree, device, dtype):
    _, first, second, _ = _basis_derivatives(samples, controls, degree)
    return tuple(torch.as_tensor(matrix, device=device, dtype=dtype) for matrix in (first, second))


class FirstOrderBoundaryConstrainedBSpline(nn.Module):
    """Affine 44-D free-coordinate representation of boundary-feasible paths."""

    num_control_points = 26
    degree = 3
    state_points = 22
    state_dimension = 44
    semantic_version = PATH_REPRESENTATION_SEMANTIC_VERSION
    demonstration_fit_curvature_audit_points = 1001
    # These candidates are part of the demonstration-target construction, not
    # trainable hyperparameters.  The unregularized fit is retained whenever it
    # is already curvature-feasible.  Only a failing fit enters this frozen
    # coarse-to-fine regularization ladder.
    demonstration_fit_smoothness_weights = (
        0.0,
        1e-4,
        3e-4,
        1e-3,
        3e-3,
        1e-2,
        3e-2,
        1e-1,
        3e-1,
        1.0,
        3.0,
        10.0,
        30.0,
        100.0,
    )

    def __init__(
        self,
        *,
        dense_points: int = 200,
        fit_points: int = 50,
    ):
        super().__init__()
        if dense_points < 4:
            raise ValueError("dense_points must be at least 4")
        if fit_points < self.num_control_points:
            raise ValueError("fit_points must be at least 26")
        basis, first, second, knots = _basis_derivatives(
            dense_points,
            self.num_control_points,
            self.degree,
        )
        (
            _,
            fit_audit_first,
            fit_audit_second,
            _,
        ) = _basis_derivatives(
            self.demonstration_fit_curvature_audit_points,
            self.num_control_points,
            self.degree,
        )
        fit_basis, fit_knots = create_bspline_basis_matrix(
            fit_points,
            self.num_control_points,
            self.degree,
        )
        if not np.allclose(knots, fit_knots):
            raise AssertionError("Inconsistent knot vectors")
        beta = float(
            self.degree / (knots[self.degree + 1] - knots[self.degree])
        )
        if not math.isclose(beta, 69.0):
            raise AssertionError(f"Unexpected endpoint derivative beta={beta}")

        weights = np.ones(dense_points, dtype=np.float64)
        weights[[0, -1]] = 0.5
        weights /= dense_points - 1
        gram = basis.T @ (weights[:, None] * basis)
        fixed_indices = np.array([0, 1, 24, 25], dtype=np.int64)
        free_indices = np.arange(2, 24, dtype=np.int64)
        free_from_fixed = np.linalg.solve(
            gram[np.ix_(free_indices, free_indices)],
            gram[np.ix_(free_indices, fixed_indices)],
        )

        edge_count = self.num_control_points - 1
        indices = np.arange(self.num_control_points, dtype=np.float64)
        position_prior_covariance = (
            np.minimum(indices[:, None], indices[None, :])
            - indices[:, None] * indices[None, :] / edge_count
        ) / edge_count**2
        projection = np.zeros(
            (self.num_control_points, self.num_control_points),
            dtype=np.float64,
        )
        projection[np.ix_(free_indices, free_indices)] = np.eye(
            len(free_indices)
        )
        projection[np.ix_(free_indices, fixed_indices)] = free_from_fixed
        projected_covariance = (
            projection @ position_prior_covariance @ projection.T
        )
        free_covariance = projected_covariance[
            np.ix_(free_indices, free_indices)
        ]
        free_covariance = 0.5 * (
            free_covariance + free_covariance.T
        )
        source_factor = np.linalg.cholesky(free_covariance)

        self.dense_points = int(dense_points)
        self.fit_points = int(fit_points)
        self.beta = beta
        self.register_buffer(
            "basis", torch.as_tensor(basis, dtype=torch.float64)
        )
        self.register_buffer(
            "first_basis", torch.as_tensor(first, dtype=torch.float64)
        )
        self.register_buffer(
            "second_basis", torch.as_tensor(second, dtype=torch.float64)
        )
        # Target fitting uses a denser, fixed grid than deployed trajectory
        # sampling so narrow curvature peaks cannot slip through the fit
        # admission check.  These deterministic matrices are not checkpoint
        # state; keeping them non-persistent preserves decoder compatibility.
        self.register_buffer(
            "fit_audit_first_basis",
            torch.as_tensor(fit_audit_first, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "fit_audit_second_basis",
            torch.as_tensor(fit_audit_second, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "fit_basis", torch.as_tensor(fit_basis, dtype=torch.float64)
        )
        self.register_buffer(
            "free_from_fixed",
            torch.as_tensor(free_from_fixed, dtype=torch.float64),
        )
        self.register_buffer(
            "source_factor",
            torch.as_tensor(source_factor, dtype=torch.float64),
        )
        self.register_buffer(
            "source_factor_inverse",
            torch.as_tensor(
                np.linalg.inv(source_factor), dtype=torch.float64
            ),
        )
        self.register_buffer(
            "canonical_chord",
            torch.stack(
                [
                    torch.linspace(0.0, 1.0, self.num_control_points),
                    torch.zeros(self.num_control_points),
                ],
                dim=1,
            ).to(torch.float64),
        )

    @staticmethod
    def _validate_pose(pose: torch.Tensor, name: str) -> torch.Tensor:
        pose = torch.as_tensor(pose)
        if pose.ndim == 1:
            pose = pose.unsqueeze(0)
        if pose.ndim != 2 or pose.shape[1] < 3:
            raise ValueError(f"{name} must have shape (B,>=3)")
        return pose

    def _condition(
        self,
        start_pose: torch.Tensor,
        goal_pose: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        start_pose = self._validate_pose(start_pose, "start_pose").to(
            device=device, dtype=dtype
        )
        goal_pose = self._validate_pose(goal_pose, "goal_pose").to(
            device=device, dtype=dtype
        )
        if start_pose.shape[0] != goal_pose.shape[0]:
            raise ValueError("start_pose and goal_pose batch mismatch")
        chord = goal_pose[:, :2] - start_pose[:, :2]
        distance = torch.linalg.vector_norm(chord, dim=1)
        if torch.any(distance <= 1e-8):
            raise ValueError("Start and goal positions must differ")
        theta = torch.atan2(chord[:, 1], chord[:, 0])
        start_relative = start_pose[:, 2] - theta
        goal_relative = goal_pose[:, 2] - theta
        start_direction = torch.stack(
            [torch.cos(start_relative), torch.sin(start_relative)], dim=1
        )
        goal_direction = torch.stack(
            [torch.cos(goal_relative), torch.sin(goal_relative)], dim=1
        )
        return (
            start_pose,
            goal_pose,
            distance,
            theta,
            start_direction,
            goal_direction,
        )

    def fixed_canonical_controls(
        self,
        start_direction: torch.Tensor,
        goal_direction: torch.Tensor,
    ) -> torch.Tensor:
        batch = start_direction.shape[0]
        fixed = torch.empty(
            batch,
            4,
            2,
            dtype=start_direction.dtype,
            device=start_direction.device,
        )
        fixed[:, 0] = 0.0
        fixed[:, 1] = start_direction / self.beta
        fixed[:, 2] = (
            torch.tensor(
                [1.0, 0.0],
                dtype=start_direction.dtype,
                device=start_direction.device,
            )
            - goal_direction / self.beta
        )
        fixed[:, 3] = torch.tensor(
            [1.0, 0.0],
            dtype=start_direction.dtype,
            device=start_direction.device,
        )
        return fixed

    def canonical_source_mean(
        self,
        start_direction: torch.Tensor,
        goal_direction: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fixed = self.fixed_canonical_controls(
            start_direction, goal_direction
        )
        chord = self.canonical_chord.to(
            device=fixed.device, dtype=fixed.dtype
        )
        chord_fixed = chord[[0, 1, 24, 25]]
        chord_free = chord[2:24]
        fixed_delta = fixed - chord_fixed.unsqueeze(0)
        free_mean = chord_free.unsqueeze(0) - torch.einsum(
            "ij,bjk->bik",
            self.free_from_fixed.to(
                device=fixed.device, dtype=fixed.dtype
            ),
            fixed_delta,
        )
        return free_mean, fixed

    def canonical_control_points(
        self,
        state: torch.Tensor,
        start_direction: torch.Tensor,
        goal_direction: torch.Tensor,
    ) -> torch.Tensor:
        state = torch.as_tensor(state)
        if state.ndim == 2:
            state = state.unsqueeze(0)
        if state.ndim != 3 or state.shape[1:] != (22, 2):
            raise ValueError("state must have shape (B,22,2)")
        if start_direction.shape != (state.shape[0], 2):
            raise ValueError("start_direction must have shape (B,2)")
        if goal_direction.shape != (state.shape[0], 2):
            raise ValueError("goal_direction must have shape (B,2)")
        mean, fixed = self.canonical_source_mean(
            start_direction, goal_direction
        )
        factor = self.source_factor.to(
            device=state.device, dtype=state.dtype
        )
        free = mean + torch.einsum("ij,bjk->bik", factor, state)
        controls = torch.empty(
            state.shape[0],
            self.num_control_points,
            2,
            device=state.device,
            dtype=state.dtype,
        )
        controls[:, 0] = fixed[:, 0]
        controls[:, 1] = fixed[:, 1]
        controls[:, 2:24] = free
        controls[:, 24] = fixed[:, 2]
        controls[:, 25] = fixed[:, 3]
        return controls

    @staticmethod
    def _to_global(
        canonical: torch.Tensor,
        start_xy: torch.Tensor,
        distance: torch.Tensor,
        theta: torch.Tensor,
        *,
        translate: bool,
    ) -> torch.Tensor:
        cosine = torch.cos(theta)
        sine = torch.sin(theta)
        x = canonical[..., 0]
        y = canonical[..., 1]
        global_value = torch.stack(
            [
                distance[:, None] * (cosine[:, None] * x - sine[:, None] * y),
                distance[:, None] * (sine[:, None] * x + cosine[:, None] * y),
            ],
            dim=-1,
        )
        if translate:
            global_value = global_value + start_xy[:, None]
        return global_value

    def decode_control_points(
        self,
        state: torch.Tensor,
        start_pose: torch.Tensor,
        goal_pose: torch.Tensor,
    ) -> torch.Tensor:
        state = torch.as_tensor(state)
        if state.ndim == 2:
            state = state.unsqueeze(0)
        condition = self._condition(
            start_pose,
            goal_pose,
            dtype=state.dtype,
            device=state.device,
        )
        start, _, distance, theta, start_direction, goal_direction = condition
        canonical = self.canonical_control_points(
            state, start_direction, goal_direction
        )
        return self._to_global(
            canonical,
            start[:, :2],
            distance,
            theta,
            translate=True,
        )

    def evaluate(
        self,
        state: torch.Tensor,
        start_pose: torch.Tensor,
        goal_pose: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        control = self.decode_control_points(state, start_pose, goal_pose)
        basis = self.basis.to(device=control.device, dtype=control.dtype)
        first_basis = self.first_basis.to(
            device=control.device, dtype=control.dtype
        )
        second_basis = self.second_basis.to(
            device=control.device, dtype=control.dtype
        )
        position = torch.einsum("nc,bcd->bnd", basis, control)
        first = torch.einsum("nc,bcd->bnd", first_basis, control)
        second = torch.einsum("nc,bcd->bnd", second_basis, control)
        speed = torch.linalg.vector_norm(first, dim=-1)
        yaw = torch.atan2(first[..., 1], first[..., 0])
        numerator = torch.abs(
            first[..., 0] * second[..., 1]
            - first[..., 1] * second[..., 0]
        )
        curvature = numerator / speed.clamp_min(1e-10).pow(3)
        return {
            "control_points": control,
            "position": position,
            "first_derivative": first,
            "second_derivative": second,
            "speed": speed,
            "yaw": yaw,
            "curvature": curvature,
        }

    def derivatives_on_grid(self, control, num_points):
        """Evaluate analytic derivatives of controls in their existing units."""
        basis = _derivative_grid(num_points, self.num_control_points, self.degree, control.device, control.dtype)
        return tuple(torch.einsum("nc,bcd->bnd", matrix, control) for matrix in basis)

    def endpoint_yaw_errors(
        self,
        state: torch.Tensor,
        start_pose: torch.Tensor,
        goal_pose: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return wrapped analytic endpoint-yaw errors for test/assertions."""
        state = torch.as_tensor(state)
        start_pose = self._validate_pose(start_pose, "start_pose").to(
            device=state.device, dtype=state.dtype
        )
        goal_pose = self._validate_pose(goal_pose, "goal_pose").to(
            device=state.device, dtype=state.dtype
        )
        geometry = self.evaluate(state, start_pose, goal_pose)
        start_error = torch.atan2(
            torch.sin(geometry["yaw"][:, 0] - start_pose[:, 2]),
            torch.cos(geometry["yaw"][:, 0] - start_pose[:, 2]),
        ).abs()
        goal_error = torch.atan2(
            torch.sin(geometry["yaw"][:, -1] - goal_pose[:, 2]),
            torch.cos(geometry["yaw"][:, -1] - goal_pose[:, 2]),
        ).abs()
        return start_error, goal_error

    def audit_curvature(
        self,
        state: torch.Tensor,
        start_pose: torch.Tensor,
        goal_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Return analytic curvature on the fixed 1001-point fit audit grid."""
        control = self.decode_control_points(state, start_pose, goal_pose)
        first = torch.einsum(
            "nc,bcd->bnd",
            self.fit_audit_first_basis.to(
                device=control.device, dtype=control.dtype
            ),
            control,
        )
        second = torch.einsum(
            "nc,bcd->bnd",
            self.fit_audit_second_basis.to(
                device=control.device, dtype=control.dtype
            ),
            control,
        )
        speed = torch.linalg.vector_norm(first, dim=-1)
        cross = torch.abs(
            first[..., 0] * second[..., 1]
            - first[..., 1] * second[..., 0]
        )
        return cross / speed.clamp_min(1e-10).pow(3)

    def assert_endpoint_yaw(
        self,
        state: torch.Tensor,
        start_pose: torch.Tensor,
        goal_pose: torch.Tensor,
        *,
        tolerance: float = 5e-4,
    ) -> None:
        """Assert the representation invariant using analytic derivatives."""
        start_error, goal_error = self.endpoint_yaw_errors(
            state, start_pose, goal_pose
        )
        maximum = torch.maximum(start_error, goal_error).amax()
        if not bool(torch.isfinite(maximum)) or float(maximum) > tolerance:
            raise AssertionError(
                "First-order boundary path invariant failed: "
                f"max error={float(maximum):.6g} rad, tolerance={tolerance}"
            )

    def encode_canonical_controls(
        self,
        canonical_controls: torch.Tensor,
        start_direction: torch.Tensor,
        goal_direction: torch.Tensor,
    ) -> torch.Tensor:
        canonical_controls = torch.as_tensor(canonical_controls)
        if canonical_controls.ndim == 2:
            canonical_controls = canonical_controls.unsqueeze(0)
        mean, fixed = self.canonical_source_mean(
            start_direction, goal_direction
        )
        boundary = canonical_controls[:, [0, 1, 24, 25]]
        tolerance = (
            2e-5 if canonical_controls.dtype == torch.float32 else 1e-10
        )
        if not torch.allclose(boundary, fixed, rtol=0.0, atol=tolerance):
            error = float((boundary - fixed).abs().max())
            raise ValueError(
                f"Controls violate first-order boundary, max error={error}"
            )
        inverse = self.source_factor_inverse.to(
            device=canonical_controls.device,
            dtype=canonical_controls.dtype,
        )
        return torch.einsum(
            "ij,bjk->bik",
            inverse,
            canonical_controls[:, 2:24] - mean,
        )

    def fit_demonstration(self, trajectory, *, curvature_limit=None):
        return fit_demonstration(self, trajectory, curvature_limit=curvature_limit)


BoundaryConstrainedPathRepresentation = FirstOrderBoundaryConstrainedBSpline
