"""ROS1 worker. Own one ODE world and a fresh move_base process per arm."""

from collections import deque
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time
import traceback
from xml.etree import ElementTree as ET

import actionlib
from actionlib_msgs.msg import GoalStatus
from gazebo_msgs.msg import ContactsState, LinkState, ModelState
from gazebo_msgs.srv import GetLinkState, GetModelState, GetPhysicsProperties, SetLinkState, SetModelState
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Twist
from grid_map_msgs.msg import GridMap
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
import numpy as np
import psutil
import rospy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, MultiArrayLayout
from tf.transformations import euler_from_quaternion, quaternion_from_matrix, quaternion_from_euler

from simulation.reset_settling import settled_window
from .controller_profiles import TEB_REFERENCE, controller_parameters, verify_controller
from .metrics import CollisionEnvelope, immobile, scout_body, summarize, tilt_degrees
from .obstacle_spawner import Obstacle, clear_obstacles, spawn_obstacles, verify_obstacles
from .scene_builder import Grid
from .smoke_runner import ASSETS, YRF, write_json


ROBOT = "my_ugv"
URDF = TEB_REFERENCE / "frozen_robot.urdf"


def wait_for(check, seconds, description):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not rospy.is_shutdown():
        result = check()
        if result:
            return result
        time.sleep(.025)
    raise RuntimeError(f"Timeout waiting for {description}")


def free_ports(ports):
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))


@contextmanager
def owned_process(command, log, cwd, graceful_timeout=20):
    with log.open("w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   cwd=cwd, start_new_session=True)
        try:
            yield process
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=graceful_timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


def reap_children():
    children = psutil.Process().children(recursive=True)
    listed = [{"pid": p.pid, "name": p.name(), "status": p.status()} for p in children]
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(children, timeout=5)
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                break
        except ChildProcessError:
            break
    return {"reaped_after_graceful_shutdown": listed,
            "remaining": [p.pid for p in psutil.Process().children(recursive=True)]}


def world_launch(run, first_start, first_height):
    launch = ET.Element("launch")
    world = ET.SubElement(launch, "include", file=str(TEB_REFERENCE / "empty_world_owned.launch"))
    for name, value in {"world_name": str(ASSETS / "world/map_my/map_my.world"),
                        "gui": "false", "physics": "ode", "server_required": "true",
                        "no_core_library": str(TEB_REFERENCE / "no_gazebo_core.so")}.items():
        ET.SubElement(world, "arg", name=name, value=value)
    ET.SubElement(launch, "node", pkg="tf", type="static_transform_publisher",
                  name="map_to_odom", args="0 0 0 0 0 0 map odom 50")
    ET.SubElement(launch, "param", name="robot_description", textfile=str(URDF))
    x, y, yaw = first_start
    ET.SubElement(launch, "node", pkg="gazebo_ros", type="spawn_model", name="spawn_urdf",
                  args=f"-param robot_description -urdf -x {x} -y {y} -z {first_height+.55} -Y {yaw} -model {ROBOT}")
    ET.SubElement(launch, "node", pkg="robot_state_publisher", type="robot_state_publisher",
                  name="ugv_state_publisher")
    path = run / "world.launch"
    ET.ElementTree(launch).write(path, encoding="unicode")
    return path


def _pose_sample(pose, twist, stamp):
    p, q = pose.position, pose.orientation
    roll, pitch, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
    return dict(stamp_s=stamp, x=p.x, y=p.y, z=p.z,
                roll=roll, pitch=pitch, yaw=yaw,
                linear_x=twist.linear.x, linear_y=twist.linear.y, linear_z=twist.linear.z,
                angular_x=twist.angular.x, angular_y=twist.angular.y, angular_z=twist.angular.z)


class Motion:
    def __init__(self):
        self.samples = deque(maxlen=7000)
        self.commands = deque(maxlen=7000)
        self.odom = rospy.Subscriber("/odom", Odometry, self._odom, queue_size=100)
        self.cmd = rospy.Subscriber("/cmd_vel", Twist, self._command, queue_size=100)
        self.stop = rospy.Publisher("/cmd_vel", Twist, queue_size=2)
        self.reference = rospy.Publisher("/mpt/global_path", RosPath, queue_size=1, latch=True)
        self.occupancy = rospy.Publisher("/gazebo_benchmark/map", OccupancyGrid, queue_size=1, latch=True)
        self.subgrid = rospy.Publisher("/subgrid_map", GridMap, queue_size=1, latch=True)
        self.get_link = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)
        self.set_link = rospy.ServiceProxy("/gazebo/set_link_state", SetLinkState)
        self.set_model = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

    def _odom(self, msg):
        self.samples.append(_pose_sample(msg.pose.pose, msg.twist.twist, msg.header.stamp.to_sec()))

    def _command(self, msg):
        self.commands.append((rospy.get_time(), msg.linear.x, msg.angular.z))

    def actual_pose(self):
        response = self.get_link(f"{ROBOT}::base_link", "world")
        if not response.success:
            raise RuntimeError(response.status_message)
        state = response.link_state
        return _pose_sample(state.pose, state.twist, rospy.get_time())

    def settle(self, pose, grid):
        self.stop.publish(Twist())
        x, y, yaw = pose
        r, c = grid.indices([x, y])
        normal = grid.normals[r, c]
        heading = np.array([np.cos(yaw), np.sin(yaw), 0.])
        forward = heading - normal * np.dot(normal, heading)
        forward /= np.linalg.norm(forward)
        matrix = np.eye(4)
        matrix[:3, :3] = np.column_stack([forward, np.cross(normal, forward), normal])
        orientation = Quaternion(*quaternion_from_matrix(matrix))
        state = ModelState(model_name=ROBOT, pose=Pose(Point(x, y, float(grid.height_at(x, y))+.33),
                                                      orientation), reference_frame="world")
        response = self.set_model(state)
        if not response.success:
            raise RuntimeError(response.status_message)
        for location in ("front_left", "front_right", "rear_left", "rear_right"):
            name = f"{ROBOT}::{location}_wheel_link"
            current = self.get_link(name, "world")
            if not current.success:
                raise RuntimeError(current.status_message)
            result = self.set_link(LinkState(link_name=name, pose=current.link_state.pose, reference_frame="world"))
            if not result.success:
                raise RuntimeError(result.status_message)
        begun = rospy.get_time()

        history = []

        def stable():
            self.stop.publish(Twist())
            history.append(self.actual_pose())
            return settled_window(history, begun, rospy.get_time())

        measurements = wait_for(stable, 20, f"stable robot at {pose}")
        sample = self.actual_pose()
        odom = self.samples[-1]
        odom_delta = np.linalg.norm([sample[k]-odom[k] for k in ("x", "y")])
        pos_error = np.hypot(sample["x"]-x, sample["y"]-y)
        yaw_error = abs(np.arctan2(np.sin(sample["yaw"]-yaw), np.cos(sample["yaw"]-yaw)))
        if pos_error > .20 or yaw_error > .25 or odom_delta > .04:
            raise RuntimeError(f"Reset mismatch: {pos_error=:.3f}, {yaw_error=:.3f}, {odom_delta=:.3f}")
        return {"world_pose": sample, "position_error_m": float(pos_error), "yaw_error_rad": float(yaw_error),
                "odom_vs_world_xy_m": float(odom_delta), "settling": measurements}


def publish_scene(motion, scene, grid):
    # nav_msgs rows increase with y. GridMap uses columns along -Y, rows along
    # -X, and Eigen column-major serialization.
    occupancy = OccupancyGrid()
    occupancy.header.frame_id = "map"
    occupancy.header.stamp = rospy.Time.now()
    encoded = scene["costmap_occupancy"]
    occupancy.info.resolution = float(scene["costmap_resolution"])
    occupancy.info.height, occupancy.info.width = encoded.shape
    xmin, _, ymin, _ = grid.bounds
    occupancy.info.origin = Pose(Point(xmin, ymin, 0), Quaternion(w=1))
    occupancy.data = encoded.ravel().tolist()
    msg = GridMap()
    msg.info.header = occupancy.header
    msg.info.resolution = grid.resolution
    msg.info.length_x = len(grid.x) * grid.resolution
    msg.info.length_y = len(grid.y) * grid.resolution
    msg.info.pose = Pose(Point(float(grid.x.mean()), float(grid.y.mean()), 0), Quaternion(w=1))
    layers = {"elevation": grid.elevation, **{f"normal_{axis}": grid.normals[..., i] for i, axis in enumerate("xyz")},
              "obstacle_mask": scene["obstacle_mask"], "obstacle_height": scene["obstacle_height"]}
    for name, values in layers.items():
        msg.layers.append(name)
        dims = [MultiArrayDimension("column_index", len(grid.y), values.size),
                MultiArrayDimension("row_index", len(grid.x), len(grid.x))]
        msg.data.append(Float32MultiArray(MultiArrayLayout(dims, 0), values[::-1, ::-1].ravel().tolist()))
    motion.occupancy.publish(occupancy)
    motion.subgrid.publish(msg)
    return {"map_topic": motion.occupancy.name, "subgrid_layers": list(layers),
            "origin_xy": [xmin, ymin], "subgrid_resolution_m": grid.resolution,
            "costmap_resolution_m": occupancy.info.resolution,
            "costmap_obstacle_cells": int(np.count_nonzero(encoded == 100)),
            "subgrid_obstacle_cells": int(np.count_nonzero(scene["obstacle_mask"])),
            "unknown_cells": int(np.count_nonzero(~scene["observed"]))}


class ContactRecorder:
    def __init__(self, obstacles):
        self.matches = deque()
        self.subscribers = [rospy.Subscriber(f"/gazebo_benchmark/contacts/{solid.name}", ContactsState,
                                             self.record, callback_args=solid.name, queue_size=10)
                            for solid in obstacles]

    def record(self, msg, name):
        for state in msg.states:
            pair = [state.collision1_name, state.collision2_name]
            if any(ROBOT in part for part in pair) and any(name in part for part in pair):
                self.matches.append((rospy.get_time(), max(state.depths, default=0.), pair))

    def close(self):
        for sub in self.subscribers:
            sub.unregister()


def move_to(motion, process, client, contacts, envelope, reference, goal_pose, config, artifact, setup_ms, plan_ms):
    message = RosPath()
    message.header.frame_id = "map"
    message.header.stamp = rospy.Time.now()
    for x, y, yaw in reference:
        point = PoseStamped(header=message.header, pose=Pose(Point(x, y, 0),
                                                           Quaternion(*quaternion_from_euler(0, 0, yaw))))
        message.poses.append(point)
    motion.reference.publish(message)
    begun = rospy.get_time()
    deadline = time.monotonic() + max(105., 2*config["timeout_s"])
    last_clock = begun
    last_clock_progress = time.monotonic()
    samples = []
    depth = 0.
    client.send_goal(MoveBaseGoal(target_pose=message.poses[-1]))
    reason = "timeout"
    try:
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"move_base died with status {process.returncode}")
            now, clock = time.monotonic(), rospy.get_time()
            if clock > last_clock:
                last_clock, last_clock_progress = clock, now
            if now > deadline or now-last_clock_progress > 3:
                raise RuntimeError("Gazebo simulation clock stalled or exceeded the wall watchdog")
            if samples and clock-samples[-1]["stamp_s"] < .045:
                time.sleep(.007)
                continue
            sample = motion.actual_pose()
            stamp = sample["stamp_s"]
            sample["clearance_m"] = envelope.clearance([sample["x"], sample["y"], sample["z"]],
                                                        [sample["roll"], sample["pitch"], sample["yaw"]])
            samples.append(sample)
            depth = max((d for t, d, _ in list(contacts.matches) if t >= begun), default=0.)
            if depth > .002 or (sample["clearance_m"] is not None and sample["clearance_m"] < -.002):
                reason = "collision"
                break
            if tilt_degrees(sample["roll"], sample["pitch"]) >= 90:
                reason = "rollover"
                break
            state = client.get_state()
            if state == GoalStatus.SUCCEEDED:
                reason = "controller_succeeded"
                break
            if state in (GoalStatus.ABORTED, GoalStatus.REJECTED, GoalStatus.LOST, GoalStatus.PREEMPTED):
                reason = "controller_stopped"
                break
            if stamp-begun >= config["timeout_s"]:
                break
            if len(samples) > 1 and immobile(
                np.array([s["stamp_s"] for s in samples]), [[s["x"], s["y"]] for s in samples],
                config["immobility_s"], config["immobility_displacement_m"],
            ):
                reason = "immobile"
                break
            time.sleep(.007)
        action_state = client.get_state()
        state_text = client.get_goal_status_text()
    finally:
        client.cancel_goal()
        motion.stop.publish(Twist())
        write_json(artifact / "motion.json", {"samples": samples, "gazebo_contacts": list(contacts.matches)})
    metrics, series = summarize(samples, reference, goal_pose, reason=reason, plan_ms=plan_ms, setup_ms=setup_ms,
                                contact_depth=depth, position_tolerance=config["goal_position_tolerance_m"],
                                yaw_tolerance=config["goal_yaw_tolerance_rad"])
    commanded = [cmd for cmd in list(motion.commands) if begun <= cmd[0] <= samples[-1]["stamp_s"]]
    return {"metrics": metrics, "series": series,
            "trajectory_xy": [[sample["x"], sample["y"]] for sample in samples],
            "action_state": action_state, "action_state_text": state_text, "obs_samples": len(samples),
            "commands_received": len(commanded),
            "nonzero_commands_received": sum(abs(cmd[1]) + abs(cmd[2]) > 1e-5 for cmd in commanded)}


def arm(run, config, task, name, path_key, grid, scene, motion, contacts, envelope, obstacles):
    artifact = run / f"task_{task['id']}" / name / path_key
    artifact.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    reset = motion.settle(task["start"], grid)
    world_solids = verify_obstacles(obstacles)
    if rospy.has_param("/move_base"):
        rospy.delete_param("/move_base")
    params = controller_parameters(config, name)
    rospy.set_param("/move_base", params)
    executable = YRF / "devel/lib/move_base/move_base"
    with owned_process([str(executable), "__name:=move_base"], artifact / "move_base.log", run, 8) as process:
        client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
        try:
            def ready():
                if process.poll() is not None:
                    raise RuntimeError(f"move_base failed to start with code {process.returncode}")
                return (client.action_client.pub_goal.get_num_connections()
                        and motion.reference.get_num_connections()
                        and (name != "cap_local" or motion.subgrid.get_num_connections()))
            wait_for(ready, 35, "action server, external plan and costmap transports")
            evidence = verify_controller(config, name, process.pid)
            # Compare the grids on the controller's published topics to the
            # source occupancy. Occupied centers must remain lethal in both.
            expected = scene["costmap_occupancy"] == 100
            for layer in ("local_costmap", "global_costmap"):
                msg = rospy.wait_for_message(f"/move_base/{layer}/costmap", OccupancyGrid, timeout=8)
                values = np.asarray(msg.data).reshape(msg.info.height, msg.info.width)
                origin = msg.info.origin.position
                if (values.shape != expected.shape or not np.allclose([origin.x, origin.y],
                        [grid.bounds[0], grid.bounds[2]])
                        or not np.isclose(msg.info.resolution, scene["costmap_resolution"])
                        or not np.array_equal(values == 100, expected)):
                    raise RuntimeError(f"{layer} does not match the Gazebo scene occupancy")
                evidence[f"{layer}_verified_lethal_cells"] = int(np.count_nonzero(expected))
            actual = rospy.get_param("/move_base")
            evidence["active_parameters"] = str(artifact / "active_move_base_parameters.json")
            write_json(artifact / "active_move_base_parameters.json", actual)
            write_json(artifact / "controller_preflight.json", evidence)
            setup_ms = (time.monotonic()-started)*1000 + task["scene_setup_ms"]
            result = move_to(motion, process, client, contacts, envelope, scene[path_key], task["goal"], config,
                             artifact, setup_ms, task["plan_time_ms"][path_key])
            final = motion.actual_pose()
            return {"task_id": task["id"], "profile": name, "reference": path_key, "reset": reset,
                    "obstacle_pose_verified": world_solids,
                    "preflight": evidence, "world_pose_after": final, "artifact_dir": str(artifact), **result}
        finally:
            client.stop_tracking_goal()


def execute(run, names):
    started = time.monotonic()
    manifest = json.loads((run / "manifest.json").read_text())
    config = manifest["config"]
    free_ports([config["ros_port"], config["gazebo_port"]])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")

    def stop(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    results = {"world": {}, "scenes": [], "trials": []}
    first = manifest["tasks"][0]
    with np.load(run / f"task_{first['id']}.npz") as arrays:
        grid = Grid(arrays["x"], arrays["y"], arrays["elevation"], arrays["normals"], .2)
        first_height = float(grid.height_at(*first["start"][:2]))
    launch = world_launch(run, first["start"], first_height)
    try:
        with owned_process(["roslaunch", str(launch)], run / "world.log", run):
            # Wait for the new master before rospy attempts registration.
            def master_ready():
                try:
                    with socket.create_connection(("127.0.0.1", config["ros_port"]), timeout=.2):
                        return True
                except OSError:
                    return False
            wait_for(master_ready, 35, "isolated ROS master")
            rospy.init_node("gazebo_benchmark", disable_signals=True)
            rospy.wait_for_message("/clock", Clock, timeout=100)
            rospy.wait_for_service("/gazebo/get_physics_properties", timeout=35)
            physics = rospy.ServiceProxy("/gazebo/get_physics_properties", GetPhysicsProperties)()
            if not physics.success or physics.time_step != .001 or physics.max_update_rate != 1000:
                raise RuntimeError("Unexpected Gazebo ODE timing")
            state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)("map_my", "world")
            if not state.success or any(abs(getattr(state.pose.position, axis)) > 1e-6 for axis in "xyz"):
                raise RuntimeError("map_my world transform changed at runtime")
            clock = rospy.get_time()
            wall = time.monotonic()
            time.sleep(3)
            results["world"] = {"physics": "ode", "step_size_s": physics.time_step,
                                "max_update_rate_hz": physics.max_update_rate,
                                "rtf_preflight": (rospy.get_time()-clock)/(time.monotonic()-wall),
                                "ros_master": os.environ["ROS_MASTER_URI"],
                                "gazebo_master": os.environ["GAZEBO_MASTER_URI"]}
            motion = Motion()
            wait_for(lambda: list(motion.samples), 35, "Scout odometry")
            body = scout_body(URDF)
            for task in manifest["tasks"]:
                with np.load(run / f"task_{task['id']}.npz") as arrays:
                    scene = {name: arrays[name] for name in arrays.files if name != "points"}
                grid = Grid(scene["x"], scene["y"], scene["elevation"], scene["normals"], .2)
                obstacles = [Obstacle(**spec) for spec in task["obstacles"]]
                envelope = CollisionEnvelope(body, obstacles)
                try:
                    spawn_obstacles(obstacles)
                    contacts = ContactRecorder(obstacles)
                    try:
                        validation = {"task_id": task["id"], "start": motion.settle(task["start"], grid),
                                      "goal": motion.settle(task["goal"], grid)}
                        validation["published_scene"] = publish_scene(motion, scene, grid)
                        results["scenes"].append(validation)
                        for name in names:
                            keys = ("cap_path",) if name == "cap_local" else ("good_path", "bad_path")
                            for key in keys:
                                print(f"Task {task['id']} {name} {key}", flush=True)
                                try:
                                    row = arm(run, config, task, name, key, grid, scene, motion, contacts, envelope, obstacles)
                                    print(row["metrics"], flush=True)
                                except Exception:
                                    row = {"task_id": task["id"], "profile": name, "reference": key,
                                           "infrastructure_error": traceback.format_exc(),
                                           "artifact_dir": str(run / f"task_{task['id']}" / name / key)}
                                    print(row["infrastructure_error"], flush=True)
                                results["trials"].append(row)
                                write_json(run / "execution.json", results)
                    finally:
                        contacts.close()
                finally:
                    clear_obstacles([solid.name for solid in obstacles])
    except (Exception, KeyboardInterrupt):
        results["infrastructure_error"] = traceback.format_exc()
        print(results["infrastructure_error"], flush=True)
    finally:
        results["cleanup"] = reap_children()
        try:
            free_ports([config["ros_port"], config["gazebo_port"]])
            results["cleanup"]["ports_released"] = True
        except OSError:
            results["cleanup"]["ports_released"] = False
        results["wall_time_s"] = time.monotonic()-started
        write_json(run / "execution.json", results)
    return int("infrastructure_error" in results or any("infrastructure_error" in t for t in results["trials"])
               or any(t["profile"] == "cap_local" and not t.get("nonzero_commands_received")
                      for t in results["trials"])
               or bool(results["cleanup"]["remaining"]) or not results["cleanup"]["ports_released"])


if __name__ == "__main__":
    sys.exit(execute(Path(sys.argv[1]), sys.argv[2:]))
