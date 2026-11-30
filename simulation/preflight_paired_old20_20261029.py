"""Record the live controller/map contract before the paired historical replay."""
import json
import time
import xmlrpc.client
from pathlib import Path

import rosnode
import rosgraph
import rospy
from gazebo_msgs.srv import GetPhysicsProperties
from grid_map_msgs.msg import GridMap
from rosgraph_msgs.msg import Clock

RUN = Path('/home/sdu/MPT/simulation/ros_ws/runtime/paired_old20_replay_20261029')


def main():
    rospy.init_node('mpt_paired_old20_preflight', anonymous=True)
    message = rospy.wait_for_message('/subgrid_map', GridMap, timeout=180)
    required = {'elevation', 'normal_x', 'normal_y', 'normal_z', 'obstacle_mask', 'obstacle_height'}
    assert required.issubset(message.layers), message.layers
    assert message.info.length_x > 0 and message.info.length_y > 0
    first = rospy.wait_for_message('/clock', Clock, timeout=10).clock.to_sec()
    started = time.monotonic()
    time.sleep(5)
    last = rospy.wait_for_message('/clock', Clock, timeout=10).clock.to_sec()
    real_time_factor = (last - first) / (time.monotonic() - started)
    assert real_time_factor > .8, real_time_factor
    node_uri = rosnode.get_api_uri(rosgraph.Master('/mpt_paired_old20_preflight'), '/move_base')
    code, _, pid = xmlrpc.client.ServerProxy(node_uri).getPid('/mpt_paired_old20_preflight')
    assert code == 1
    libraries = sorted({line.split()[-1] for line in Path(f'/proc/{pid}/maps').read_text().splitlines()
                        if 'libteb_local_planner.so' in line})
    assert libraries == ['/home/sdu/yrf/devel/lib/libteb_local_planner.so'], libraries
    parameters = rospy.get_param('/move_base')
    reference = json.loads((RUN.parent / 'forest_stage2_cap20_20261028/active_move_base_parameters.json').read_text())
    differences = {k: {'previous_run': reference.get(k), 'paired_run': parameters.get(k)}
                   for k in reference.keys() | parameters.keys() if reference.get(k) != parameters.get(k)}
    (RUN / 'active_move_base_parameters.json').write_text(json.dumps(parameters, indent=2)+'\n')
    (RUN / 'emitted_robot.urdf').write_text(rospy.get_param('/robot_description'))
    physics = rospy.ServiceProxy('/gazebo/get_physics_properties', GetPhysicsProperties)()
    record = dict(real_time_factor=real_time_factor, clock_s=last, move_base_pid=pid,
        loaded_planner_libraries=libraries, subgrid_layers=message.layers,
        subgrid_dimensions_m=[message.info.length_x, message.info.length_y],
        parameter_differences_from_oct28=differences,
        physics_time_step=physics.time_step, physics_max_update_rate=physics.max_update_rate,
        goal_xy_tolerance_m=parameters['TebLocalPlannerROS']['xy_goal_tolerance'],
        goal_yaw_tolerance_rad=parameters['TebLocalPlannerROS']['yaw_goal_tolerance'])
    (RUN / 'controller_preflight.json').write_text(json.dumps(record, indent=2)+'\n')
    assert not differences, differences
    assert record['goal_xy_tolerance_m'] == .35 and record['goal_yaw_tolerance_rad'] == .35
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
