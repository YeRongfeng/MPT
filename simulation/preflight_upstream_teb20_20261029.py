"""Check that the controller swap actually loads upstream TEB, not CAP."""
import json
import time
import xmlrpc.client
from pathlib import Path

import rosgraph
import rosnode
import rospy
from gazebo_msgs.srv import GetPhysicsProperties
from grid_map_msgs.msg import GridMap
from rosgraph_msgs.msg import Clock

RUN = Path('/home/sdu/MPT/simulation/ros_ws/runtime/upstream_teb20_20261029')


def differences(a, b, prefix=''):
    result = {}
    for key in a.keys() | b.keys():
        path = f'{prefix}/{key}'
        if isinstance(a.get(key),dict) and isinstance(b.get(key),dict):
            result.update(differences(a[key],b[key],path))
        elif a.get(key) != b.get(key):
            result[path] = {'CAP':a.get(key),'upstream_TEB':b.get(key)}
    return result


def main():
    rospy.init_node('mpt_upstream_teb_preflight',anonymous=True)
    message = rospy.wait_for_message('/subgrid_map',GridMap,timeout=180)
    assert {'elevation','normal_x','normal_y','normal_z','obstacle_mask'}.issubset(message.layers)
    first = rospy.wait_for_message('/clock',Clock,timeout=10).clock.to_sec()
    started = time.monotonic()
    time.sleep(5)
    last = rospy.wait_for_message('/clock',Clock,timeout=10).clock.to_sec()
    factor = (last-first)/(time.monotonic()-started)
    assert factor>.8, factor
    master = rosgraph.Master('/mpt_upstream_teb_preflight')
    uri = rosnode.get_api_uri(master,'/move_base')
    _,_,pid = xmlrpc.client.ServerProxy(uri).getPid('/mpt_upstream_teb_preflight')
    libraries = sorted({line.split()[-1] for line in Path(f'/proc/{pid}/maps').read_text().splitlines()
                        if 'teb' in line and '.so' in line})
    assert libraries == ['/opt/ros/noetic/lib/libteb_local_planner.so'],libraries
    subscribers = [topic for topic,nodes in master.getSystemState()[1] if '/move_base' in nodes]
    assert '/subgrid_map' not in subscribers, subscribers
    parameters = rospy.get_param('/move_base')
    previous = RUN.parent/'paired_old20_replay_20261029'
    reference = json.loads((previous/'active_move_base_parameters.json').read_text())
    changed = differences(reference,parameters)
    (RUN/'active_move_base_parameters.json').write_text(json.dumps(parameters,indent=2)+'\n')
    urdf = rospy.get_param('/robot_description')
    (RUN/'emitted_robot.urdf').write_text(urdf)
    assert urdf == (previous/'emitted_robot.urdf').read_text()
    physics = rospy.ServiceProxy('/gazebo/get_physics_properties',GetPhysicsProperties)()
    record = dict(real_time_factor=factor,clock_s=last,move_base_pid=pid,
        loaded_planner_libraries=libraries,move_base_subscribed_topics=subscribers,
        CAP_terrain_subscription=False,parameter_differences_from_CAP=changed,
        robot_description_equal_to_CAP_run=True,physics_time_step=physics.time_step,
        physics_max_update_rate=physics.max_update_rate,subgrid_layers=message.layers)
    expected = {'/base_local_planner':{'CAP':'teb_local_planner/TebLocalPlannerROS',
                                    'upstream_TEB':'mpt_upstream_teb/TebLocalPlannerROS'}}
    # These fields exist in the newer CAP implementation but are absent from
    # the installed upstream0.9.1 configuration header and dynamic cfg.
    unavailable = {'transform_tolerance','divergence_detection_enable',
        'weight_velocity_obstacle_ratio','max_number_plans_in_current_class',
        'prevent_look_ahead_poses_near_goal','obstacle_proximity_lower_bound',
        'use_proportional_saturation','trans_stopped_vel','selection_dropping_probability',
        'feasibility_check_lookahead_distance','obstacle_proximity_ratio_max_vel',
        'theta_stopped_vel','obstacle_proximity_upper_bound','max_vel_trans',
        'divergence_detection_max_chi_squared'}
    implementation_differences = {key:value for key,value in changed.items()
        if key.startswith('/TebLocalPlannerROS/') and key.rsplit('/',1)[-1] in unavailable
        and value['upstream_TEB'] is None}
    common_differences = {key:value for key,value in changed.items()
                          if key not in implementation_differences}
    assert common_differences == expected,changed
    assert physics.time_step==.001 and physics.max_update_rate==1000
    record['upstream_0p9p1_unavailable_parameter_fields'] = implementation_differences
    record['common_parameter_value_differences'] = common_differences
    record['preflight_passed'] = True
    (RUN/'controller_preflight.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)


if __name__ == '__main__':
    main()
