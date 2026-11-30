#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd /home/sdu/MPT
source scripts/hab_calibration_environment_20261029.sh
export ROS_HOME=/home/sdu/MPT/simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/ros_home
export ROS_LOG_DIR=/home/sdu/MPT/simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/ros_logs
export GAZEBO_LOG_PATH=/home/sdu/MPT/simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/gazebo_logs
calibration_unit=""
trap 'if [ -n "$calibration_unit" ]; then systemctl --user stop "$calibration_unit"; fi' EXIT
while true; do
    trial_start=$(/usr/bin/python3 -c 'import json; from pathlib import Path; p=Path("simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/trials.json"); print(len(json.loads(p.read_text())["trials"]) if p.exists() else 0)')
    if [ "$trial_start" -ge 68 ]; then break; fi
    calibration_unit="mpt-hab-wrench-batch-20261030-$trial_start"
    systemd-run --user --unit="$calibration_unit" --property=WorkingDirectory=/home/sdu/MPT \
        --property=StandardOutput=append:/home/sdu/MPT/simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/gazebo-batch-$trial_start.log \
        --property=StandardError=append:/home/sdu/MPT/simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/gazebo-batch-$trial_start.log \
        /bin/bash -c 'ulimit -c 0; source scripts/hab_calibration_environment_20261029.sh; export ROS_HOME=/home/sdu/MPT/simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/ros_home; export ROS_LOG_DIR=/home/sdu/MPT/simulation/diagnostics/hab_theory_validation_20261030/wrench_validation/ros_logs; exec /opt/ros/noetic/bin/roslaunch mpt_simulation_bridge scout_calibration.launch'
    /usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/verify_hab_wrench_20261030.py --run-dir simulation/diagnostics/hab_theory_validation_20261030/wrench_validation --batch-start "$trial_start" --batch-size 6
    systemctl --user stop "$calibration_unit"
    calibration_unit=""
done
env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib CUDA_VISIBLE_DEVICES="" \
    /home/sdu/miniconda3/envs/vim/bin/python -m simulation.validate_hab_theory_20261030 summarize
