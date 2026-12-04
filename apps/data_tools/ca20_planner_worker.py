"""Apply the raw-LAZ mask inside the canonical ROS generator for CA20 only."""

import json
import math
from pathlib import Path
import random
import sys
from threading import Lock
import time

import numpy as np
import rospy
from scipy.ndimage import label
import torch

from apps.data_tools.build_ca20_test_dataset import (
    BOUNDS, MAP_CONFIG, RESOLUTION, SEED, SCRIPTS, crossed_cells_ok, free_configuration,
)

sys.path.insert(0, str(SCRIPTS))
import terrain_dataset_generator as canonical
from stability_validation import sample_periodic_stability_esdf


def add_raw_obstacle_layers(map_data, _pointcloud, source_file):
    with np.load(Path(source_file).with_suffix(".pcseg.npz")) as segmented:
        map_data["obstacle_mask"] = segmented["mask"]
        map_data["obstacle_segmentation"] = json.loads(segmented["metadata"].item())


class NoFeasiblePair(Exception):
    pass


class CA20Generator(canonical.TerrainDatasetGenerator):
    def __init__(self):
        self.manifest_lock = Lock()
        self.last_manifest_write = -math.inf
        self.ros_parameter_snapshot = None
        super().__init__()

    def _ros_parameter_snapshot(self):
        if self.ros_parameter_snapshot is None:
            self.ros_parameter_snapshot = super()._ros_parameter_snapshot()
        return self.ros_parameter_snapshot

    def write_experiment_manifest(self):
        # Planner callbacks can overlap. Serialize the upstream writer's use
        # of its shared temporary file and avoid rewriting growing logs for each retry.
        with self.manifest_lock:
            if self.experiment_status == "running" and time.monotonic() - self.last_manifest_write < 2.0:
                return
            super().write_experiment_manifest()
            self.last_manifest_write = time.monotonic()

    def select_external_map_path(self):
        path = super().select_external_map_path()
        seed = SEED + int(Path(path).stem.split("_")[-1])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return path

    def start_new_environment(self, event):
        # Keep the frozen generator's 10-path validation profile for every crop.
        self.current_phase = "val"
        super().start_new_environment(event)

    def prepare_endpoint_obstacle_mask(self, pointcloud, grid_map_data):
        super().prepare_endpoint_obstacle_mask(pointcloud, grid_map_data)
        with np.load(Path(self.external_map_path).with_suffix(".pcseg.npz")) as segmented:
            self.raw_obstacle_mask = segmented["mask"].astype(bool)
        self.pcseg_free = free_configuration(self.raw_obstacle_mask.astype(np.float32))
        self.pcseg_labels, _ = label(self.pcseg_free)
        self.current_endpoint_obstacle_mask |= ~self.pcseg_free

    def create_occupancy_grid(self, grid_map_data=None):
        occupancy, yaw_occupancy = super().create_occupancy_grid(grid_map_data)
        binary = np.asarray(occupancy.data).reshape(self.raw_obstacle_mask.shape)
        binary[self.raw_obstacle_mask] = 100
        occupancy.data = binary.ravel().tolist()
        per_yaw = np.asarray(yaw_occupancy.data).reshape(*self.raw_obstacle_mask.shape, -1)
        per_yaw[self.raw_obstacle_mask] = 1.0
        yaw_occupancy.data = per_yaw.ravel().tolist()
        return occupancy, yaw_occupancy

    def endpoint_pair_is_feasible(self, start, target, statistics):
        def component(pose):
            col = math.floor((pose[0] - BOUNDS[0]) / RESOLUTION)
            row = math.floor((pose[1] - BOUNDS[2]) / RESOLUTION)
            return self.pcseg_labels[row, col] if 0 <= row < 100 and 0 <= col < 100 else 0

        start_component = component(start)
        return (start_component != 0 and start_component == component(target)
                and super().endpoint_pair_is_feasible(start, target, statistics))

    def clear_fallback_pair(self):
        """Find a short/simple proposal within the canonical final retry profile."""
        poses = self.current_stable_pose_candidates
        if poses is None:
            return None
        profile = self.pose_sampling_profile_for_current_path()
        if profile["complexity_class"] != "simple":
            return None
        start_xy, goal_xy = (
            (poses[np.random.randint(len(poses), size=(2, 2048)), :2][..., ::-1]
             + np.random.uniform(0.05, 0.95, size=(2, 2048, 2))) * RESOLUTION + BOUNDS[0]
        )
        offsets = goal_xy - start_xy
        distance = np.linalg.norm(offsets, axis=1)
        lower, upper = profile["target_distance_range"]
        proposed = np.flatnonzero((distance >= lower) & (distance <= upper))
        statistics = {"pairs_sampled": len(start_xy), "pairs_checked": 0,
                      "pairs_rejected": 0, "reason_counts": {}}
        self.endpoint_sampling_statistics["pairs_sampled"] += len(start_xy)
        if not len(proposed):
            return None
        direction = np.arctan2(offsets[proposed, 1], offsets[proposed, 0])
        xy = start_xy[proposed, None, :] + offsets[proposed, None, :] * np.linspace(0, 1, 80)[None, :, None]
        cells = np.floor((xy - BOUNDS[0]) / RESOLUTION).astype(int)
        sampled_clear = self.pcseg_free[cells[..., 1], cells[..., 0]].all(axis=1)
        proposed, direction, xy = proposed[sampled_clear], direction[sampled_clear], xy[sampled_clear]
        poses_on_line = np.concatenate((xy, np.broadcast_to(direction[:, None, None], (*xy.shape[:2], 1))), axis=2)
        margins = sample_periodic_stability_esdf(
            poses_on_line, self.current_trajectory_stability_esdf, BOUNDS, RESOLUTION)
        stable = (margins >= self.trajectory_stability_d_safe).all(axis=1)
        for index, yaw in zip(proposed[stable], direction[stable]):
            start, goal = start_xy[index], goal_xy[index]
            if not crossed_cells_ok(np.stack((start, goal)), self.pcseg_free, MAP_CONFIG):
                continue
            first, last = (*start, yaw), (*goal, yaw)
            if not self.endpoint_pair_is_feasible(first, last, statistics):
                continue
            profile.update(endpoint_precheck=statistics, endpoint_distance=float(distance[index]),
                           heading_mismatch_sum_rad=0.0, sampling_attempt=int(index + 1),
                           strict_profile_match=True, proposal="clear_aligned_fallback")
            self.current_pose_sampling_profile = profile
            return first, last
        return None

    def generate_pose_pair(self):
        if self.current_path_profile_retry_round >= 2:
            guided = self.clear_fallback_pair()
            if guided is not None:
                return guided
        pair = super().generate_pose_pair()
        if pair is None:
            raise NoFeasiblePair
        return pair

    def generate_next_path(self, event):
        try:
            super().generate_next_path(event)
        except NoFeasiblePair:
            self.reject_candidate("no_backend_feasible_endpoint_pair_within_sampling_budget")

    def process_trajectory(self):
        # Base callback has already checked continuous heading stability. Match
        # the frozen derivative's polyline clearance audit before saving.
        path = np.asarray(self.sample_trajectory(self.current_trajectory), dtype=np.float32)
        if crossed_cells_ok(path, self.pcseg_free, MAP_CONFIG):
            super().process_trajectory()
            return
        self.path_retry_count += 1
        self.scene_failed_attempts += 1
        self.finish_attempt_record("pcseg_clearance")
        if not self.regenerate_if_retry_limit_reached():
            self.schedule_next_path(reason="pcseg clearance")

    def reject_candidate(self, reason):
        self.finish_active_planning_attempt()
        self.cancel_timer("next_path_timer")
        self.mark_canonical_needs_return(reason)
        self.write_experiment_manifest()
        self.finish_current_phase()

    def regenerate_if_retry_limit_reached(self):
        # Keep the canonical 30-attempt retry rounds and both fallback
        # profiles. If all three rounds fail, advance the candidate stream.
        if (self.path_retry_count >= self.max_path_retries_before_regenerate
                and self.current_path_profile_retry_round >= 2):
            self.reject_candidate("no_valid_trajectory_within_three_retry_rounds")
            return True
        return super().regenerate_if_retry_limit_reached()


if __name__ == "__main__":
    # roslaunch passes the original executable to this launch-prefix wrapper.
    sys.argv.pop(1)
    canonical.add_pointcloud_obstacle_layers = add_raw_obstacle_layers
    CA20Generator().run()
