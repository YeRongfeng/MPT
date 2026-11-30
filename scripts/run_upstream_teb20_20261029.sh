#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/upstream_teb20_environment_20261029.sh
/usr/bin/python3 -c 'import json; assert json.load(open("simulation/ros_ws/runtime/upstream_teb20_20261029/controller_preflight.json"))["preflight_passed"]'
trap 'systemctl --user stop mpt-upstream-teb20-recorder-20261029.service' EXIT
/usr/bin/python3 simulation/ros_ws/runtime/upstream_teb20_20261029/run_batch.py \
    --manifest simulation/ros_ws/runtime/upstream_teb20_20261029/manifest.json \
    --plans-dir simulation/ros_ws/runtime/upstream_teb20_20261029/plans \
    --executions-dir simulation/ros_ws/runtime/upstream_teb20_20261029/executions \
    --timeout-s 60 --reset-settle-s 8 --settle-s 8 \
    --goal-position-tolerance-m 0.35 --goal-yaw-tolerance-rad 0.35 \
    --max-consecutive-infrastructure-failures 1
/usr/bin/python3 -m simulation.summarize_upstream_teb20_20261029
systemctl --user stop mpt-upstream-teb20-gazebo-20261029.service
