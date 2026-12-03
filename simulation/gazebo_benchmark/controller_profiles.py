"""Build and verify the two independently loaded controller roles."""

import json
from pathlib import Path
from urllib.parse import urlparse
import xmlrpc.client

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/eval/gazebo_benchmark.yaml"
HISTORICAL = ROOT / "simulation/ros_ws/runtime/clean_s2_gazebo_20261201"
CAP_REFERENCE = ROOT / "simulation/ros_ws/runtime/forest_hab_15_9_9p1_cap20_20261102"


def load_config(path=CONFIG):
    with open(path) as stream:
        config = yaml.safe_load(stream)
    strict = config["strict_teb"]
    names = {"legacy_loose", "strict_v1", "strict_v2"}
    if set(strict["profiles"]) != names or strict["locked_profile"] not in (None, "strict_v1", "strict_v2"):
        raise ValueError("Invalid strict TEB profile selection")
    if (strict["library"] != "/opt/ros/noetic/lib/libteb_local_planner.so"
            or config["cap_local"]["library"] != "/home/sdu/yrf/devel/lib/libteb_local_planner.so"
            or strict["subscribes_subgrid"] or not config["cap_local"]["subscribes_subgrid"]):
        raise ValueError("The controller roles must use their separately verified libraries and topics")
    expected = {"legacy_loose": (-1., 3.2), "strict_v1": (.5, 15.), "strict_v2": (.5, 40.)}
    for name, profile in strict["profiles"].items():
        if (profile["global_plan_viapoint_sep"], profile["weight_viapoint"]) != expected[name]:
            raise ValueError(f"Unexpected via-point settings for {name}")
    if config["ros_port"] == config["gazebo_port"]:
        raise ValueError("ROS and Gazebo require separate ports")
    if (config["num_candidates"], config["visible_gate_points"]) != (16, 598):
        raise ValueError("The smoke must use the published Gate@16 defaults")
    return config


def controller_parameters(config, name):
    if name == "strict_teb":
        name = config["strict_teb"]["locked_profile"]
        if name is None:
            raise ValueError("Strict TEB must be calibrated before using the locked role")
    cap = name == "cap_local"
    source = CAP_REFERENCE if cap else HISTORICAL
    params = json.loads((source / "frozen_move_base_parameters.json").read_text())
    teb = params["TebLocalPlannerROS"]
    # The same measured occupancy and collision footprint are supplied to both roles.
    outline = [[-.463, -.19], [-.414, -.350], [.414, -.350], [.463, -.19],
               [.463, .19], [.414, .350], [-.414, .350], [-.463, .19]]
    if cap:
        source_teb = yaml.safe_load(Path(config[name]["parameters"]).read_text())["TebLocalPlannerROS"]
        for key, value in config[name]["core"].items():
            if teb[key] != value or source_teb[key] != value:
                raise ValueError(f"CAP core {key} disagrees with its historical active/source parameters")
        calibration = config[name].get("calibration")
        if calibration is not None:
            if set(calibration) != {"max_vel_theta", "acc_lim_theta", "global_plan_viapoint_sep"}:
                raise ValueError("CAP calibration must specify only the steering and via-point settings")
            teb.update(calibration)
            teb["footprint_model"] = {"type": "polygon", "vertices": outline}
    else:
        profile = config["strict_teb"]["profiles"][name].copy()
        use_costmap_footprint = profile.pop("use_costmap_footprint", False)
        teb.update(profile)
        if use_costmap_footprint:
            teb["footprint_model"] = {"type": "polygon", "vertices": outline}
        if name != "legacy_loose":
            teb.update(enable_homotopy_class_planning=False, via_points_ordered=True,
                       oscillation_recovery=False, shrink_horizon_backup=False)
    for key in ("global_costmap", "local_costmap"):
        costmap = params[key]
        costmap.pop("robot_radius", None)
        costmap.update(global_frame="map", rolling_window=False, static_map=True, footprint=outline,
                       update_frequency=8.0, publish_frequency=2.0,
                       plugins=[{"name": "static_layer", "type": "costmap_2d::StaticLayer"},
                                {"name": "inflation_layer", "type": "costmap_2d::InflationLayer"}])
        costmap["static_layer"] = {
            "map_topic": "/gazebo_benchmark/map", "subscribe_to_updates": False,
            "track_unknown_space": True, "first_map_only": True,
        }
    params.update(recovery_behavior_enabled=False, clearing_rotation_allowed=False,
                  controller_patience=10.0, oscillation_timeout=0.0,
                  base_global_planner="mpt_simulation_bridge/ExternalPathGlobalPlanner")
    teb.update(xy_goal_tolerance=config["goal_position_tolerance_m"],
               yaw_goal_tolerance=config["goal_yaw_tolerance_rad"])
    return params


def verify_controller(config, name, expected_pid):
    import rosgraph
    import rosnode
    import rospy

    role = config["cap_local" if name == "cap_local" else "strict_teb"]
    master = rosgraph.Master(rospy.get_name())
    uri = rosnode.get_api_uri(master, "/move_base", skip_cache=True)
    if not uri:
        raise RuntimeError("move_base has no ROS XML-RPC endpoint")
    if urlparse(uri).hostname not in ("localhost", "127.0.0.1"):
        raise RuntimeError(f"move_base is not on the isolated local ROS network: {uri}")
    code, message, pid = xmlrpc.client.ServerProxy(uri).getPid(rospy.get_name())
    if code != 1 or pid != expected_pid:
        raise RuntimeError(f"Unexpected move_base PID {pid}: {message}")
    maps = Path(f"/proc/{pid}/maps").read_text().splitlines()
    libraries = sorted({row.split()[-1] for row in maps if "libteb_local_planner.so" in row})
    if libraries != [role["library"]]:
        raise RuntimeError(f"{name} loaded {libraries}")
    subscriptions = sorted(topic for topic, nodes in master.getSystemState()[1] if "/move_base" in nodes)
    proxy = xmlrpc.client.ServerProxy(uri)
    bus = proxy.getBusInfo(rospy.get_name())[2]
    expected = role["subscribes_subgrid"]
    connected = any(row[2] == "i" and row[3] == "TCPROS"
                    and row[4] == "/subgrid_map" and row[5] for row in bus)
    if (("/subgrid_map" in subscriptions) != expected
            or connected != expected):
        raise RuntimeError(f"{name} unexpected map subscriptions: {subscriptions}, subgrid connected={connected}")
    return {"move_base_pid": pid, "loaded_planner_libraries": libraries,
            "move_base_subscribed_topics": subscriptions, "subgrid_transport_connected": connected,
            "proc_maps_entries": [row for row in maps if libraries[0] in row]}
