"""Explicit CPU-only check on an isolated ROS master, without move_base/drivers.

Source Noetic and the built mpt_path_planner workspace before running this file.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from xmlrpc.client import ServerProxy

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    runtime = Path(args.runtime_root).resolve()
    sys.path.insert(0, str(runtime))
    run = Path(tempfile.mkdtemp(prefix="mpt_ugv_ros_", dir="/tmp"))
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    os.environ.update(ROS_MASTER_URI=f"http://127.0.0.1:{port}", ROS_IP="127.0.0.1",
                      ROS_HOSTNAME="127.0.0.1", ROS_HOME=str(run / "home"), ROS_LOG_DIR=str(run / "logs"))
    processes = []

    def start(command, log_name):
        process = subprocess.Popen(command, stdout=(run / log_name).open("w"),
                                   stderr=subprocess.STDOUT, start_new_session=True)
        processes.append(process)

    def wait_for(predicate, description, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("Timed out: " + description)

    try:
        start(["/opt/ros/noetic/bin/roscore", "-p", str(port)], "master.log")

        def master_ready():
            try:
                return ServerProxy(os.environ["ROS_MASTER_URI"]).getPid("/ugv_check")[0] == 1
            except OSError:
                return False

        wait_for(master_ready, "isolated master startup", 20)
        start(["/opt/ros/noetic/bin/roslaunch", "mpt_path_planner", "ugv.launch",
               "runtime_root:=" + str(runtime), "checkpoint:=" + str(Path(args.checkpoint).resolve()),
               "python:=" + sys.executable, "device:=cpu", "publish_rate:=10"], "nodes.log")

        import rospy
        from grid_map_msgs.msg import GridMap
        from nav_msgs.srv import GetPlan, GetPlanRequest
        from std_srvs.srv import Trigger
        from deployment.maps import TerrainMap, terrain_from_grid_map, terrain_to_grid_map

        rospy.init_node("ugv_interface_check", anonymous=True, disable_signals=True)
        rospy.wait_for_service("/path_meanflow/make_plan", timeout=45)
        rospy.wait_for_service("/terrain_receiver/reset", timeout=10)
        latest = [None]
        subscriber = rospy.Subscriber("/full_grid_map", GridMap, lambda msg: latest.__setitem__(0, msg))
        publisher = rospy.Publisher("/uav/terrain_updates", GridMap, queue_size=10)
        wait_for(lambda: publisher.get_num_connections() > 0, "receiver subscription")

        def block(x, width, *, stamp=100, height=200, y=-32.9):
            xx, yy = x + np.arange(width) * 0.2, y + np.arange(height) * 0.2
            zeros = np.zeros((height, width), np.float32)
            # Asymmetric values detect swapped axes and reversed storage.
            elevation = (xx[None, :] * 0.01 + yy[:, None] * 0.02).astype(np.float32)
            return TerrainMap({"elevation": elevation, "normal_x": zeros.copy(),
                               "normal_y": zeros.copy(), "normal_z": zeros + 1,
                               "obstacle_mask": zeros.copy()}, xx, yy, "map", stamp, 0.2)

        def current_map():
            return terrain_from_grid_map(latest[0]) if latest[0] is not None and latest[0].layers else None

        publisher.publish(terrain_to_grid_map(block(11.1, 100)))
        wait_for(lambda: current_map() is not None and len(current_map().x) == 100, "first partial map")
        second = terrain_to_grid_map(block(31.1, 100))
        # Also exercise nonzero grid_map circular-buffer indices over the wire.
        for array in second.data:
            matrix = np.array(array.data, np.float32).reshape((100, 200), order="F")
            array.data = np.roll(matrix, (17, 23), axis=(0, 1)).flatten(order="F").tolist()
        second.outer_start_index, second.inner_start_index = 17, 23
        publisher.publish(second)
        wait_for(lambda: len(current_map().x) == 200, "map expansion")
        np.testing.assert_allclose(current_map().layers["elevation"], block(11.1, 200).layers["elevation"], atol=2e-6)

        update = block(39.1, 2, height=1, y=-8.9, stamp=200)
        update.layers["obstacle_mask"][0, 0] = 1
        for values in update.layers.values():
            values[0, 1] = np.nan
        publisher.publish(terrain_to_grid_map(update))
        wait_for(lambda: current_map().layers["obstacle_mask"][120, 140] == 1
                 and np.isnan(current_map().layers["elevation"][120, 141]), "obstacle and explicit unknown")
        publisher.publish(terrain_to_grid_map(block(39.1, 2, height=1, y=-8.9, stamp=150)))
        # A distinct newer cell forces a subsequent published revision. TCPROS
        # preserves this publisher's order, so the older patch has been handled.
        publisher.publish(terrain_to_grid_map(block(39.5, 1, height=1, y=-8.9, stamp=201)))
        wait_for(lambda: current_map().stamp == 201, "delayed update handling")
        assert current_map().layers["obstacle_mask"][120, 140] == 1
        assert np.isnan(current_map().layers["elevation"][120, 141])

        request = GetPlanRequest()
        request.start.header.frame_id = request.goal.header.frame_id = "map"
        request.start.pose.position.x, request.start.pose.position.y = 30, -13
        request.start.pose.orientation.w = 1
        request.goal.pose.position.x, request.goal.pose.position.y = 35, -10
        request.goal.pose.orientation.z, request.goal.pose.orientation.w = math.sin(0.25), math.cos(0.25)
        service = rospy.ServiceProxy("/path_meanflow/make_plan", GetPlan)

        def planning_ready():
            try:
                return len(service(request).plan.poses) == 200
            except rospy.ServiceException:
                return False

        def assert_path():
            path = service(request).plan
            assert path.header.frame_id == "map" and len(path.poses) == 200
            xy = [[pose.pose.position.x, pose.pose.position.y] for pose in (path.poses[0], path.poses[-1])]
            np.testing.assert_allclose(xy, [[30, -13], [35, -10]], atol=3e-5)

        wait_for(planning_ready, "planner receiving the merged map")
        assert_path()
        assert rospy.ServiceProxy("/terrain_receiver/reset", Trigger)().success
        wait_for(lambda: latest[0] is not None and not latest[0].layers, "empty latched map after reset")

        def plan_rejected():
            try:
                service(request)
                return False
            except rospy.ServiceException as error:
                return "No valid terrain" in str(error)

        wait_for(plan_rejected, "planner invalidation on map reset")
        publisher.publish(terrain_to_grid_map(block(11.1, 200, stamp=300)))
        wait_for(lambda: current_map() is not None and current_map().stamp == 300, "full snapshot resynchronization")
        # The planner receives the same local publication on its own connection.
        wait_for(planning_ready, "planner map recovery")
        assert_path()
        result = {"status": "passed", "device": "cpu", "map_center_xy": [31, -13],
                  "map_shape": [200, 200], "two_patch_merge": True, "circular_buffer": [17, 23],
                  "grid_values_match": True, "obstacle_and_unknown_update": True,
                  "late_patch_rejected_per_cell": True, "path_points": 200,
                  "reset_invalidates_planning": True, "full_snapshot_recovers_planning": True,
                  "vehicle_control_started": False, "logs": str(run)}
        output = Path(args.output) if args.output else run / "result.json"
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    except BaseException:
        for filename in run.glob("*.log"):
            print(filename, filename.read_text(errors="replace")[-4000:])
        raise
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)


if __name__ == "__main__":
    main()
