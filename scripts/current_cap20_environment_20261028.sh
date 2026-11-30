#!/usr/bin/env bash
# Source into the Gazebo and closed-loop execution processes only.
set +u
source /home/sdu/yrf/devel/setup.bash
source /home/sdu/MPT/simulation/ros_ws/devel/setup.bash
set -u
export PATH=/usr/bin:/bin:$PATH
export ROS_MASTER_URI=http://127.0.0.1:13700
export ROS_IP=127.0.0.1
export ROS_HOSTNAME=localhost
export GAZEBO_MASTER_URI=http://127.0.0.1:13701
export ROS_HOME=/home/sdu/MPT/simulation/ros_ws/runtime/forest_stage2_cap20_20261028/ros_home
export ROS_LOG_DIR=/home/sdu/MPT/simulation/ros_ws/runtime/forest_stage2_cap20_20261028/ros_logs
export GAZEBO_LOG_PATH=/home/sdu/MPT/simulation/ros_ws/runtime/forest_stage2_cap20_20261028/gazebo_logs
export GAZEBO_MODEL_DATABASE_URI=""
export XDG_CACHE_HOME=/home/sdu/MPT/simulation/ros_ws/runtime/cache
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
