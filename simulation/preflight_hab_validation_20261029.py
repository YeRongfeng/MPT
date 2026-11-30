"""Check the held-out calibration controller and source map before execution."""
import json
import sys
import xmlrpc.client
from pathlib import Path

import numpy as np
import rosgraph
import rosnode
import rospy
from gazebo_msgs.srv import GetPhysicsProperties
from grid_map_msgs.msg import GridMap

ROOT=Path('/home/sdu/MPT')
RUN=ROOT/'simulation/diagnostics/hab_operational_calibration_20261029'
sys.path.insert(0,str(ROOT/'simulation/ros_ws/src/mpt_simulation_bridge/scripts'))
from capture_grid_map import grid_map_to_world_arrays


def main():
    rospy.init_node('mpt_hab_validation_preflight',anonymous=True)
    msg=rospy.wait_for_message('/full_grid_map',GridMap,timeout=180)
    layers,x,y=grid_map_to_world_arrays(msg)
    grid=np.load(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz')
    assert np.array_equal(x,grid['x']) and np.array_equal(y,grid['y'])
    assert all(np.array_equal(layers[k],grid[k],equal_nan=True) for k in layers)
    master=rosgraph.Master('/mpt_hab_validation_preflight');uri=rosnode.get_api_uri(master,'/move_base')
    _,_,pid=xmlrpc.client.ServerProxy(uri).getPid('/mpt_hab_validation_preflight')
    libraries=sorted({line.split()[-1] for line in Path(f'/proc/{pid}/maps').read_text().splitlines() if 'libteb_local_planner.so' in line})
    assert libraries==['/opt/ros/noetic/lib/libteb_local_planner.so'],libraries
    params=rospy.get_param('/move_base');teb=params['TebLocalPlannerROS']
    assert teb['global_plan_viapoint_sep']==.2 and teb['max_vel_x']==.8 and teb['max_vel_theta']==.1
    assert teb['xy_goal_tolerance']==.35 and teb['yaw_goal_tolerance']==.35
    urdf=rospy.get_param('/robot_description');assert urdf==(RUN/'source_robot.urdf').read_text()
    physics=rospy.ServiceProxy('/gazebo/get_physics_properties',GetPhysicsProperties)()
    assert physics.time_step==.001 and physics.max_update_rate==1000
    record=dict(preflight_passed=True,source_grid_equal=True,physical_robot_equal=True,
        loaded_planner_libraries=libraries,via_point_spacing_m=teb['global_plan_viapoint_sep'],
        max_vel_x=teb['max_vel_x'],max_vel_theta=teb['max_vel_theta'],
        goal_xy_tolerance=teb['xy_goal_tolerance'],goal_yaw_tolerance=teb['yaw_goal_tolerance'])
    (RUN/'validation/controller_preflight.json').write_text(json.dumps(record,indent=2)+'\n')
    (RUN/'validation/active_move_base_parameters.json').write_text(json.dumps(params,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
