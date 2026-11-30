cmake_minimum_required(VERSION 3.0.2)
project(mpt_path_planner)

find_package(catkin REQUIRED COMPONENTS
  costmap_2d geometry_msgs grid_map_msgs nav_core nav_msgs pluginlib roscpp rospy std_msgs std_srvs
)
catkin_package(
  LIBRARIES mpt_path_meanflow_global_planner
  CATKIN_DEPENDS costmap_2d geometry_msgs nav_core nav_msgs pluginlib roscpp
)

include_directories(${catkin_INCLUDE_DIRS})
add_library(mpt_path_meanflow_global_planner src/global_planner.cpp)
target_compile_features(mpt_path_meanflow_global_planner PUBLIC cxx_std_14)
target_link_libraries(mpt_path_meanflow_global_planner ${catkin_LIBRARIES})

catkin_install_python(PROGRAMS scripts/path_meanflow_node.py scripts/terrain_receiver_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(TARGETS mpt_path_meanflow_global_planner
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION})
install(FILES plugin.xml DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
