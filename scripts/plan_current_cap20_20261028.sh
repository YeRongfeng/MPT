#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
method="$1"
set +u
source /opt/ros/noetic/setup.bash
if [[ "$method" == t_hybrid_astar ]]; then
    source baselines/t_hybrid_ws/devel/setup.bash
    export MPT_ROS_MASTER_PORT=13520
elif [[ "$method" == uneven_planner ]]; then
    source baselines/uneven_planner_ws/devel/setup.bash
    export MPT_ROS_MASTER_PORT=13620
fi
set -u
export PATH=/usr/bin:/bin:$PATH
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib:${LD_LIBRARY_PATH:-}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/mpt-cap20-mpl
export ROS_HOME=/home/sdu/MPT/simulation/ros_ws/runtime/forest_stage2_cap20_20261028/planning_ros_home
if [[ "$method" == path_meanflow || "$method" == neural_astar ]]; then
    export CUDA_VISIBLE_DEVICES=0
else
    export CUDA_VISIBLE_DEVICES=""
fi
exec /home/sdu/miniconda3/envs/vim/bin/python -u -m simulation.plan_current_cap20 --method "$method"
