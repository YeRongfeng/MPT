#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/paired_old20_environment_20261029.sh
/usr/bin/python3 simulation/preflight_paired_old20_20261029.py
/usr/bin/python3 simulation/ros_ws/runtime/paired_old20_replay_20261029/run_paired_batch.py \
    --manifest simulation/ros_ws/runtime/paired_old20_replay_20261029/manifest.json \
    --plans-dir simulation/ros_ws/runtime/paired_old20_replay_20261029/plans \
    --executions-dir simulation/ros_ws/runtime/paired_old20_replay_20261029/executions \
    --timeout-s 60 --reset-settle-s 8 --settle-s 8 \
    --goal-position-tolerance-m 0.35 --goal-yaw-tolerance-rad 0.35 \
    --max-consecutive-infrastructure-failures 1
/usr/bin/python3 simulation/summarize_paired_old20_20261029.py
systemctl --user stop mpt-paired-old20-gazebo-20261029.service
