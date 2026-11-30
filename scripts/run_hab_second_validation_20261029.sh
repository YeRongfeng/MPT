#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/hab_calibration_environment_20261029.sh
export ROS_HOME=/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/ros_home
export ROS_LOG_DIR=/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/ros_logs
export GAZEBO_LOG_PATH=/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/gazebo_logs
calibration_unit=""
trap 'if [ -n "$calibration_unit" ]; then systemctl --user stop "$calibration_unit"; fi' EXIT
while true; do
    trial_start=$(/usr/bin/python3 -c 'import json; from pathlib import Path; p=Path("simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/plane_trials.json"); print(len(json.loads(p.read_text())["trials"]) if p.exists() else 0)')
    if [ "$trial_start" -ge 60 ]; then break; fi
    if [ "$trial_start" -eq 12 ] && [ ! -f simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/frozen_predictions.json ]; then
        env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib CUDA_VISIBLE_DEVICES="" \
            /home/sdu/miniconda3/envs/vim/bin/python -m simulation.hab_second_validation_20261029 freeze
    fi
    calibration_unit="mpt-hab-second-batch-20261029-$trial_start"
    systemd-run --user --unit="$calibration_unit" --property=WorkingDirectory=/home/sdu/MPT \
        --property=StandardOutput=append:/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/gazebo-batch-$trial_start.log \
        --property=StandardError=append:/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/gazebo-batch-$trial_start.log \
        /bin/bash -c 'source scripts/hab_calibration_environment_20261029.sh; export ROS_HOME=/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/ros_home; export ROS_LOG_DIR=/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/ros_logs; exec /opt/ros/noetic/bin/roslaunch mpt_simulation_bridge scout_calibration.launch'
    /usr/bin/python3 simulation/diagnostics/hab_operational_calibration_20261029/second_plane_validation/measure.py --batch-start "$trial_start" --batch-size 6
    systemctl --user stop "$calibration_unit"
    calibration_unit=""
done
/usr/bin/python3 -m simulation.hab_second_validation_20261029 summarize
