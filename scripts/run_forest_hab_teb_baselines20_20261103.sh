#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/forest_hab_teb_baselines20_environment_20261103.sh
trap 'systemctl --user stop mpt-forest-hab-teb-baselines20-gazebo-20261103.service' EXIT
/usr/bin/python3 simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/preflight.py
/usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py \
    --manifest simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/manifest.json \
    --plans-dir simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/plans \
    --executions-dir simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103/executions \
    --methods uneven_planner t_hybrid_astar neural_astar \
    --timeout-s 60 --reset-settle-s 8 --settle-s 8 \
    --goal-position-tolerance-m 0.35 --goal-yaw-tolerance-rad 0.35 \
    --max-consecutive-infrastructure-failures 1
env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python CUDA_VISIBLE_DEVICES="" \
    MPLCONFIGDIR=/tmp/mpt-hab-cap20-summary-mpl \
    /home/sdu/miniconda3/envs/vim/bin/python -m simulation.summarize_hab_teb_baselines20_20261103
