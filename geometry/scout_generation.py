"""Shared Scout candidate generation contract and ROS-independent admission.

Legacy MPT labels are deliberately unchanged. This contract is for a NEW
dataset: physical upward normals, height-resolved points, and audited curves.
The slope pilot is not certification of rough-terrain or turning execution.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, distance_transform_edt
from scipy.spatial import cKDTree

from geometry.scout import (
    SCOUT_GEOMETRY, footprint_yaw_map, orient_normals_upward,
    stability_yaw_map, support_margin,
)

CONTRACT_ID = "scout_generation_physical_normals_points_bspline_v1"
CONTRACT = {
    "id": CONTRACT_ID,
    "normal_semantics": "physical_world_unit_upward",
    "slope_cap_deg": 39.0,
    "curvature_limit_m_inv": 1.6,
    "planner_profile_semantics": "saved_legacy_search_optimizer_restored_20261020",
    "optimizer_curvature_limit_m_inv": 1.6,
    "optimizer_curvature_regularization": 0.01,
    "optimizer_integration_samples": 16,
    "curvature_status": "candidate_not_execution_calibrated",
    "planner_max_speed_mps": 0.5,
    "speed_status": "restored_planning_parameter_not_execution_calibration",
    "max_acc_lon_mps2": 5.0,
    "max_acc_lat_mps2": 10.0,
    "search_yaw_resolution_rad": 3.15,
    "search_max_nodes": 0,
    "search_max_nodes_semantics": "zero_uses_original_xy_grid_node_pool",
    "search_time_interval_s": 1.2,
    "search_collision_spacing_m": 0.06,
    "search_max_steer_rad": 0.4,
    "front_end_semantics": "astar_finite_motion_immutable_open_entries_v2",
    "optimizer_semantics": "alm_unscaled_feasibility_reset_penalty_v2",
    "yaw_boundary_semantics": "exact_goal_before_unwrap_v1",
    "optimizer_outer_iterations": 10,
    "optimizer_min_cxi": 0.8,
    "optimizer_max_sigma": 0.05,
    "acceleration_status": "retained_optimizer_gravity_compensated_limits_not_execution_calibrated",
    "execution_status": "smooth_plane_hold_straight_pilot_only_turning_unverified",
    "position_tolerance_m": 0.02,
    "endpoint_yaw_tolerance_rad": 0.05,
    "tangent_yaw_tolerance_rad": 0.1,
    "collision_point_padding_m": 0.01,
    "wheel_support_band_m": 0.02,
    "max_surface_interpolation_distance_m": 0.3,
    "interpolation_status": "candidate_local_surface_support_limit_not_sensor_accuracy_bound",
    "path_audit_spacing_m": 0.05,
    "curve_audit_min_points": 1001,
    "support_margin_threshold_m": 0.0,
    "full_dataset_ready": False,
}
MODEL_CONTRACT = Path(__file__).resolve().parents[1]/"simulation/diagnostics/scout_contract_20261019/scout_contract.json"


def physical_normals(normals):
    normals = orient_normals_upward(np.asarray(normals, dtype=float))
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.maximum(norm, 1e-12)


def compute_scout_yaw_bins(nx, ny, nz, yaw_bins=36):
    normal = physical_normals(np.stack([nx, ny, nz], -1))
    slope = np.degrees(np.arctan2(np.linalg.norm(normal[..., :2], axis=-1), normal[..., 2]))
    valid = np.isfinite(normal).all(-1) & (np.linalg.norm(normal, axis=-1) > .5)
    return ((stability_yaw_map(normal, yaw_bins) > 0)
            & (slope[..., None] <= CONTRACT["slope_cap_deg"])
            & valid[..., None]).astype(np.float32)


def densify_path(path, spacing=0.05, max_yaw_step=np.deg2rad(2)):
    path = np.asarray(path, dtype=float)
    yaw = np.unwrap(path[:, 2])
    result = []
    for i, distance in enumerate(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)):
        count = max(1, int(np.ceil(distance/spacing)), int(np.ceil(abs(yaw[i+1]-yaw[i])/max_yaw_step)))
        t = np.arange(count)/count
        result.append(np.column_stack([path[i, :2]+t[:, None]*(path[i+1, :2]-path[i, :2]),
                                       yaw[i]+t*(yaw[i+1]-yaw[i])]))
    return np.concatenate(result+[path[-1:]])


class ScoutGenerationAudit:
    """Point-cloud collision admission, not a watertight mesh safety proof.

    Unknown cells and outside-map body coverage are rejected. All non-wheel
    collision primitives are checked against ground AND retained raw points;
    wheel points in the local ground support band are legitimate contacts.
    """
    def __init__(self, grid, points, contract=CONTRACT, model_contract=MODEL_CONTRACT):
        self.contract = dict(contract)
        self.grid = grid
        self.bounds = tuple(grid["bounds"])
        self.resolution = float(grid["resolution"])
        self.elevation = np.asarray(grid["elevation"], dtype=float)
        self.normals = physical_normals(np.stack([grid[k] for k in ("normal_x", "normal_y", "normal_z")], -1))
        self.observed = np.asarray(grid["observed_mask"], bool)
        observed_distance = (distance_transform_edt(~self.observed)*self.resolution
                             if self.observed.any() else np.full(self.elevation.shape, np.inf))
        self.known = (np.asarray(grid["valid_mask"], bool)
                      & (observed_distance <= self.contract["max_surface_interpolation_distance_m"]+1e-9)
                      & np.isfinite(self.elevation) & np.isfinite(self.normals).all(-1)
                      & (np.linalg.norm(self.normals, axis=-1) > .5))
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("A finite retained XYZ collision cloud is required")
        self.points = points
        self.tree = cKDTree(points)
        model = json.loads(Path(model_contract).read_text())
        self.volumes = [c for c in model["collision_volumes_base_frame"] if not c["zero_volume_placeholder"]]
        self.geometry = SCOUT_GEOMETRY
        self.base_height = self.geometry.wheel_radius_m-self.geometry.wheel_center_z_m
        self.cloud_radius = max(np.linalg.norm(c["aabb_base_min_m"]) for c in self.volumes)+.1
        self.cloud_radius = max(self.cloud_radius, max(np.linalg.norm(c["aabb_base_max_m"]) for c in self.volumes)+.1)
        self._representation = None
        self._occupancy_cache = {}

    def sample(self, values, xy, order=1):
        col = (xy[:, 0]-self.bounds[0])/self.resolution-.5
        row = (xy[:, 1]-self.bounds[2])/self.resolution-.5
        return map_coordinates(values, [row, col], order=order, mode="nearest")

    def planner_occupancy(self, yaw_bins):
        """Conservative low-return XY prefilter; final gate uses 3-D volumes."""
        if yaw_bins in self._occupancy_cache:
            return self._occupancy_cache[yaw_bins].copy()
        xy = self.points[:, :2]
        z = self.sample(self.elevation, xy)
        residual = self.points[:, 2]-z
        # High canopy returns are not automatically ground obstacles. This is
        # only a search proxy; sensor/body collision is checked at true height.
        above = (residual > .05) & (residual < .6)
        col = np.floor((xy[:, 0]-self.bounds[0])/self.resolution).astype(int)
        row = np.floor((xy[:, 1]-self.bounds[2])/self.resolution).astype(int)
        h, w = self.known.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        blocked = np.zeros((h, w), bool)
        selected = above & inside
        blocked[row[selected], col[selected]] = True
        clear = footprint_yaw_map(self.known & ~blocked, self.resolution, yaw_bins)
        support = compute_scout_yaw_bins(*(self.normals[..., i] for i in range(3)), yaw_bins=yaw_bins)
        result = (clear & (support > .5)).astype(np.float32)
        self._occupancy_cache[yaw_bins] = result
        return result.copy()

    def _pose_frame(self, pose, normal, ground_z):
        normal = normal/max(np.linalg.norm(normal), 1e-12)
        c, s = np.cos(pose[2]), np.sin(pose[2])
        forward = np.array([c, s, -(normal[0]*c+normal[1]*s)/normal[2]])
        forward /= np.linalg.norm(forward)
        rotation = np.column_stack([forward, np.cross(normal, forward), normal])
        origin = np.array([pose[0], pose[1], ground_z+self.base_height/normal[2]])
        return rotation, origin

    def _body_at_pose(self, pose, normal, ground_z):
        rotation, origin = self._pose_frame(pose, normal, ground_z)
        local_points = (self.points[self.tree.query_ball_point(origin, self.cloud_radius)]-origin) @ rotation
        for volume in self.volumes:
            transform = np.asarray(volume["base_from_collision"])
            if volume["type"] == "box":
                half = np.asarray(volume["size_m"])/2
            elif volume["type"] == "cylinder":
                half = np.array([volume["radius_m"], volume["radius_m"], volume["length_m"]/2])
            else:
                half = np.repeat(volume["radius_m"], 3)
            corners = np.array([[x, y, z] for x in (-half[0], half[0])
                                for y in (-half[1], half[1]) for z in (-half[2], half[2])])
            world_corners = (corners @ transform[:3, :3].T+transform[:3, 3]) @ rotation.T+origin
            lo, hi = world_corners[:, :2].min(0), world_corners[:, :2].max(0)
            if lo[0] < self.bounds[0] or hi[0] >= self.bounds[1] or lo[1] < self.bounds[2] or hi[1] >= self.bounds[3]:
                return "body_outside_map"
            col0, row0 = np.floor((lo-np.array([self.bounds[0], self.bounds[2]]))/self.resolution).astype(int)
            col1, row1 = np.floor((hi-np.array([self.bounds[0], self.bounds[2]]))/self.resolution).astype(int)
            if not self.known[row0:row1+1, col0:col1+1].all():
                return "body_unknown_coverage"
            if not len(local_points):
                continue
            collision_points = (local_points-transform[:3, 3]) @ transform[:3, :3]
            padding = self.contract["collision_point_padding_m"]
            if volume["type"] == "box":
                hit = (np.abs(collision_points) <= half+padding).all(1)
            elif volume["type"] == "cylinder":
                hit = ((np.linalg.norm(collision_points[:, :2], axis=1) <= volume["radius_m"]+padding)
                       & (np.abs(collision_points[:, 2]) <= volume["length_m"]/2+padding))
            else:
                hit = np.linalg.norm(collision_points, axis=1) <= volume["radius_m"]+padding
            if "wheel_link" in volume["link"]:
                # Base-frame signed distance to the centre support plane.
                # Do not exempt elevated terrain from wheel collision checks.
                hit &= local_points[:, 2]+self.base_height > self.contract["wheel_support_band_m"]
            if hit.any():
                return "point_collision:"+volume["link"]
        return None

    def audit_poses(self, poses):
        poses = np.asarray(poses, dtype=float)
        if not np.isfinite(poses).all():
            return {"valid": False, "reason": "non_finite_pose"}
        normals = np.stack([self.sample(self.normals[..., i], poses[:, :2]) for i in range(3)], -1)
        normals = physical_normals(normals)
        slope = np.degrees(np.arctan2(np.linalg.norm(normals[:, :2], axis=1), normals[:, 2]))
        margin = support_margin(normals, poses[:, 2])
        report = {"valid": False, "samples": len(poses), "max_slope_deg": float(slope.max()),
                  "minimum_support_margin_m": float(margin.min())}
        if not np.isfinite(margin).all() or not (margin > 0).all():
            return {**report, "reason": "support"}
        if (slope > self.contract["slope_cap_deg"]+1e-6).any():
            return {**report, "reason": "slope"}
        elevation = self.sample(self.elevation, poses[:, :2])
        for index, (pose, normal, height) in enumerate(zip(poses, normals, elevation)):
            reason = self._body_at_pose(pose, normal, height)
            if reason:
                return {**report, "reason": reason, "first_invalid_sample": index}
        return {**report, "valid": True, "reason": None}

    def audit_path(self, path, start_pose, goal_pose):
        """Admit raw sampled path AND the actual 44-D training representation."""
        import torch
        from boundary_constrained_path import FirstOrderBoundaryConstrainedBSpline

        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[0] < 3 or path.shape[1] != 3 or not np.isfinite(path).all():
            return {"valid": False, "reason": "invalid_path"}, None
        for name, actual, required in (("start", path[0], start_pose), ("goal", path[-1], goal_pose)):
            yaw_error = abs(np.arctan2(np.sin(actual[2]-required[2]), np.cos(actual[2]-required[2])))
            if np.linalg.norm(actual[:2]-required[:2]) > self.contract["position_tolerance_m"] or yaw_error > self.contract["endpoint_yaw_tolerance_rad"]:
                return {"valid": False, "reason": name+"_pose"}, None
        # Independent tangent admission avoids fitting away sideways motion.
        delta = np.diff(path[:, :2], axis=0)
        distance = np.linalg.norm(delta, axis=1)
        if (distance < 1e-8).any():
            return {"valid": False, "reason": "degenerate_segment"}, None
        heading = np.arctan2(delta[:, 1], delta[:, 0])
        mean_yaw = .5*(np.unwrap(path[:, 2])[:-1]+np.unwrap(path[:, 2])[1:])
        tangent_error = np.abs(np.arctan2(np.sin(heading-mean_yaw), np.cos(heading-mean_yaw)))
        if tangent_error.max() > self.contract["tangent_yaw_tolerance_rad"]:
            return {"valid": False, "reason": "tangent_yaw", "max_error_rad": float(tangent_error.max())}, None
        raw = self.audit_poses(densify_path(path, self.contract["path_audit_spacing_m"]))
        if not raw["valid"]:
            return {"valid": False, "reason": "raw:"+raw["reason"], "raw": raw}, None
        length = float(distance.sum())
        points = max(self.contract["curve_audit_min_points"], int(np.ceil(length/self.contract["path_audit_spacing_m"]))*4+1)
        if self._representation is None or self._representation.basis.shape[0] != points:
            self._representation = FirstOrderBoundaryConstrainedBSpline(dense_points=points)
        rep = self._representation
        state, diagnostics = rep.fit_demonstration(path, curvature_limit=self.contract["curvature_limit_m_inv"])
        start = torch.tensor(path[0:1], dtype=torch.float32)
        goal = torch.tensor(path[-1:], dtype=torch.float32)
        with torch.no_grad():
            geometry = rep.evaluate(state, start, goal)
        curvature = float(geometry["curvature"].max())
        if not np.isfinite(curvature) or curvature > self.contract["curvature_limit_m_inv"]+1e-6:
            return {"valid": False, "reason": "training_curvature", "max_curvature_m_inv": curvature}, None
        curve = np.column_stack([geometry["position"][0].numpy(), geometry["yaw"][0].numpy()])
        fitted = self.audit_poses(densify_path(curve, self.contract["path_audit_spacing_m"]))
        report = {"valid": fitted["valid"], "reason": None if fitted["valid"] else "training:"+fitted["reason"],
                  "contract": self.contract, "raw": raw, "training_curve": fitted,
                  "training_start_pose": path[0].tolist(), "training_goal_pose": path[-1].tolist(),
                  "max_training_curvature_m_inv": curvature, "fit": asdict(diagnostics)}
        return report, state.detach().cpu().numpy()
