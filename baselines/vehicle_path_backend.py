"""Common continuous vehicle-path backend for controlled frontend comparisons.

This is an adaptation, not part of the original Neural A* method. The same
boundary-constrained fit and optional existing path corrector are available to
every frontend. It changes neither the checkpoint nor the formal CAP config.
"""

from dataclasses import asdict
import time

import numpy as np
import torch

from boundary_constrained_path import FirstOrderBoundaryConstrainedBSpline
from grad_optimizer import (apply_privileged_path_correction,
                            build_signed_mask_distance_map, trajectory_validity_metrics)
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG


class VehiclePathBackend:
    def __init__(self, cost_map, mask, *, max_iterations=80):
        self.representation = FirstOrderBoundaryConstrainedBSpline()
        self.cost_map = torch.as_tensor(cost_map, dtype=torch.float32)
        self.mask = torch.as_tensor(mask, dtype=torch.float32)
        self.signed_mask = build_signed_mask_distance_map(self.mask, MAP_CONFIG.cost_map_info(), device='cpu')
        self.max_iterations = int(max_iterations)
        if self.max_iterations < 0:
            raise ValueError('max_iterations must be nonnegative')

    def fit(self, path, start, goal):
        """Impose requested endpoint tangent directions through spline controls.

        The interior XY route is shared input to the existing deterministic
        curvature-aware fitting procedure. Endpoint yaw is never inferred from
        the frontend or substituted for the requested task yaw.
        """
        started = time.perf_counter()
        xy = np.asarray(path, dtype=np.float64)[:, :2]
        route = np.column_stack((xy, np.zeros(len(xy))))
        start, goal = np.asarray(start), np.asarray(goal)
        np.testing.assert_allclose(xy[[0, -1]], np.stack((start[:2], goal[:2])), atol=3e-5)
        route[0], route[-1] = start, goal
        state, diagnostics = self.representation.fit_demonstration(route, curvature_limit=SAFETY_COST_CONFIG.curvature_limit)
        return state.unsqueeze(0), asdict(diagnostics), time.perf_counter() - started

    @torch.no_grad()
    def evaluate(self, state, start, goal):
        start = torch.as_tensor(start, dtype=torch.float32).reshape(1, 3)
        goal = torch.as_tensor(goal, dtype=torch.float32).reshape(1, 3)
        geometry = self.representation.evaluate(state, start, goal)
        audit = self.representation.audit_curvature(state, start, goal)
        metrics = trajectory_validity_metrics(
            geometry['position'], self.cost_map, MAP_CONFIG.cost_map_info(),
            analytic_yaw=geometry['yaw'], analytic_curvature=geometry['curvature'],
            analytic_curvature_audit=audit, mask=self.mask,
            signed_mask_distance_map=self.signed_mask,
            d_safe=0.0, start_pose=start, goal_pose=goal,
            condition_ids=torch.zeros(1, dtype=torch.long),
        )
        scalar = {key: value.reshape(-1)[0].item() for key, value in metrics.items()
                  if torch.as_tensor(value).numel() == 1}
        scalar['max_curvature'] = float(audit.max())
        scalar['candidate_found'] = bool(scalar['finite_ok'])
        scalar['returned_feasible'] = bool(scalar['strict_valid'])
        path = torch.cat((geometry['position'], geometry['yaw'][..., None]), -1)[0].numpy()
        return scalar, path

    def correct(self, state, start, goal):
        started = time.perf_counter()
        initial, _ = self.evaluate(state, start, goal)
        # The stop rule is the same for both frontends. Already feasible
        # candidates remain exact fixed points and consume no optimizer steps.
        if initial['returned_feasible'] or self.max_iterations == 0:
            return state.clone(), 0, time.perf_counter() - started
        corrected = apply_privileged_path_correction(
            state, start, goal, self.cost_map, MAP_CONFIG.cost_map_info(),
            mask=self.mask, signed_mask_distance_map=self.signed_mask,
            iterations=self.max_iterations, lr=0.05, grad_clip_norm=5.0,
            proposal_weight=0.002, proximity_metric='physical_path_mse',
            robust_identity_margin=0.0,
        )
        return corrected['corrected_path_coordinates'], len(corrected['history']), time.perf_counter() - started
