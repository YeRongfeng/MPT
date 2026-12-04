"""ROS1 GetPlan service backed by one resident Path MeanFlow model."""

import threading
import time

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Path
from nav_msgs.srv import GetPlan, GetPlanResponse
from std_msgs.msg import String
import torch

from path_meanflow.inference.planner import PathMeanFlowPlanner
from deployment.maps import terrain_from_grid_map
from path_meanflow.config import DEFAULT_SOURCE_SEED
from path_meanflow.config import SAFETY_COST_CONFIG


def planar_pose(message):
    position, quaternion = message.pose.position, message.pose.orientation
    q = np.asarray([quaternion.x, quaternion.y, quaternion.z, quaternion.w], dtype=float)
    length = np.linalg.norm(q)
    if not np.isfinite(q).all() or length < 1e-6:
        raise ValueError("Pose orientation must be a finite nonzero quaternion")
    x, y, z, w = q / length
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.asarray([position.x, position.y, yaw], dtype=np.float64)


class PathMeanFlowNode:
    def __init__(self):
        torch.set_num_threads(int(rospy.get_param("~threads", 1)))
        self.planner = PathMeanFlowPlanner(rospy.get_param("~checkpoint"), rospy.get_param("~device", "cpu"))
        self.seed = int(rospy.get_param("~seed", DEFAULT_SOURCE_SEED))
        self.num_candidates = int(rospy.get_param("~num_candidates", 16))
        self.curvature_limit = float(rospy.get_param("~curvature_limit", SAFETY_COST_CONFIG.curvature_limit))
        self.terrain = None
        self.planning_lock = threading.Lock()
        self.publisher = rospy.Publisher(rospy.get_param("~path_topic", "/mpt/global_path"), Path, queue_size=1, latch=True)
        self.status = rospy.Publisher("~status", String, queue_size=1, latch=True)
        self.subscriber = rospy.Subscriber(rospy.get_param("~map_topic", "/full_grid_map"), GridMap, self.map_callback, queue_size=1)
        self.service = rospy.Service("~make_plan", GetPlan, self.make_plan)
        self.status.publish("ready: waiting for terrain map and GetPlan requests")

    def map_callback(self, message):
        try:
            self.terrain = terrain_from_grid_map(message)
        except ValueError as error:
            self.terrain = None
            self.status.publish("map rejected: " + str(error))
            rospy.logerr_throttle(5, "Path MeanFlow map rejected: %s", error)

    def make_plan(self, request):
        with self.planning_lock:
            try:
                return self.plan_request(request)
            except (ValueError, RuntimeError) as error:
                self.status.publish("planning failed: " + str(error))
                raise rospy.ServiceException(str(error))

    def plan_request(self, request):
        terrain = self.terrain
        if terrain is None:
            raise ValueError("No valid terrain GridMap has been received")
        if request.start.header.frame_id != terrain.frame_id or request.goal.header.frame_id != terrain.frame_id:
            raise ValueError(f"Start and goal must both be expressed in the map frame {terrain.frame_id!r}")
        start, goal = planar_pose(request.start), planar_pose(request.goal)
        center = (start[:2] + goal[:2]) / 2
        local_start, local_goal = start.copy(), goal.copy()
        local_start[:2] -= center
        local_goal[:2] -= center
        radius = self.planner.checkpoint.get("safety_cost_config", {}).get("vehicle_radius_meters", SAFETY_COST_CONFIG.vehicle_radius_meters)
        started = time.perf_counter()
        normals, mask = terrain.crop(center, vehicle_radius_meters=radius)
        path, _, diagnostics = self.planner.plan(
            normals, mask, local_start, local_goal, seed=self.seed, num_candidates=self.num_candidates,
            curvature_limit=self.curvature_limit, return_diagnostics=True)
        path[:, :2] += center
        output = Path()
        output.header.frame_id = terrain.frame_id
        output.header.stamp = rospy.Time.now()
        for x, y, yaw in path:
            pose = PoseStamped()
            pose.header = output.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = float(np.sin(yaw / 2))
            pose.pose.orientation.w = float(np.cos(yaw / 2))
            output.poses.append(pose)
        self.publisher.publish(output)
        status = f"generated {len(path)} poses in {time.perf_counter() - started:.3f}s"
        if self.num_candidates > 1:
            status += (f" (K={self.num_candidates} visible_gate passed={diagnostics['gate_passed']} "
                       f"peak_k={diagnostics['peak_curvature_m_inv']:.2f} "
                       f"vis_stab={diagnostics['vis_min_stability_m']:.3f}m "
                       f"mask_viol={diagnostics['mask_violation_count']}; hidden zones unchecked)")
        else:
            status += " (K=1 bare; physical constraints not checked online)"
        self.status.publish(status)
        return GetPlanResponse(plan=output)


def main():
    rospy.init_node("path_meanflow")
    PathMeanFlowNode()
    rospy.spin()


if __name__ == "__main__":
    main()
