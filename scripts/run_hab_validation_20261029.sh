#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/hab_validation_environment_20261029.sh
trap 'systemctl --user stop mpt-hab-validation-recorder-20261029.service' EXIT
/usr/bin/python3 simulation/preflight_hab_validation_20261029.py
systemd-run --user --unit=mpt-hab-validation-recorder-20261029 --property=WorkingDirectory=/home/sdu/MPT \
    --property=KillSignal=SIGINT \
    --property=StandardOutput=append:/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/validation/recorder.log \
    --property=StandardError=append:/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/validation/recorder.log \
    /bin/bash -c 'source scripts/hab_validation_environment_20261029.sh; exec /opt/ros/noetic/bin/rosbag record --lz4 -O simulation/diagnostics/hab_operational_calibration_20261029/validation/execution_topics /cmd_vel /odom /move_base/status'
/usr/bin/python3 simulation/diagnostics/hab_operational_calibration_20261029/validation/run_batch.py \
    --manifest simulation/diagnostics/hab_operational_calibration_20261029/validation/manifest.json \
    --plans-dir simulation/diagnostics/hab_operational_calibration_20261029/validation/plans \
    --executions-dir simulation/diagnostics/hab_operational_calibration_20261029/validation/executions \
    --timeout-s 60 --reset-settle-s 8 --settle-s 8 \
    --goal-position-tolerance-m 0.35 --goal-yaw-tolerance-rad 0.35 \
    --max-consecutive-infrastructure-failures 1
/usr/bin/python3 -m simulation.hab_operational_validation_20261029 summarize
systemctl --user stop mpt-hab-validation-gazebo-20261029.service
