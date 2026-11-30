#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/forest_hab_teb20_environment_20261102.sh
trap 'systemctl --user stop mpt-forest-hab-teb20-gazebo-20261102.service' EXIT
/usr/bin/python3 simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb20_20261102/preflight.py
/usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py \
    --manifest simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb20_20261102/manifest.json \
    --plans-dir simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb20_20261102/plans \
    --executions-dir simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb20_20261102/executions \
    --methods path_meanflow \
    --timeout-s 60 --reset-settle-s 8 --settle-s 8 \
    --goal-position-tolerance-m 0.35 --goal-yaw-tolerance-rad 0.35 \
    --max-consecutive-infrastructure-failures 1
env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python CUDA_VISIBLE_DEVICES="" \
    MPLCONFIGDIR=/tmp/mpt-hab-cap20-summary-mpl \
    /home/sdu/miniconda3/envs/vim/bin/python -m simulation.summarize_hab_teb20_20261102
