#!/usr/bin/env bash
# ROS/Gazebo execution only; keep Conda libraries out of system ROS Python.
unset LD_LIBRARY_PATH
set +u
source /home/sdu/yrf/devel/setup.bash
source /home/sdu/MPT/simulation/ros_ws/devel/setup.bash
set -u
export PATH=/usr/bin:/bin:$PATH
export ROS_MASTER_URI=http://127.0.0.1:14740
export ROS_IP=127.0.0.1
export ROS_HOSTNAME=localhost
export GAZEBO_MASTER_URI=http://127.0.0.1:14741
export ROS_HOME=/home/sdu/MPT/simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/ros_home
export ROS_LOG_DIR=/home/sdu/MPT/simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/ros_logs
export GAZEBO_LOG_PATH=/home/sdu/MPT/simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/gazebo_logs
export GAZEBO_MODEL_DATABASE_URI=""
export XDG_CACHE_HOME=/home/sdu/MPT/simulation/ros_ws/runtime/cache
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

export ROS_PACKAGE_PATH=/home/sdu/MPT/simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/ros_packages:$ROS_PACKAGE_PATH
