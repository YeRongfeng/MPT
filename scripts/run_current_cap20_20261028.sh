#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/current_cap20_environment_20261028.sh
/usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py \
    --manifest simulation/ros_ws/runtime/forest_stage2_cap20_20261028/manifest.json \
    --plans-dir simulation/ros_ws/runtime/forest_stage2_cap20_20261028/plans \
    --executions-dir simulation/ros_ws/runtime/forest_stage2_cap20_20261028/executions \
    --timeout-s 60 --reset-settle-s 8 --settle-s 8 \
    --goal-position-tolerance-m 0.35 --goal-yaw-tolerance-rad 0.35 --resume
env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python CUDA_VISIBLE_DEVICES="" \
    MPLCONFIGDIR=/tmp/mpt-cap20-mpl \
    /home/sdu/miniconda3/envs/vim/bin/python -m simulation.summarize_current_cap20
systemctl --user stop mpt-forest-cap20-gazebo-20261028.service
