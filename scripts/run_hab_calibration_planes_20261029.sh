#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
source scripts/hab_calibration_environment_20261029.sh
calibration_unit=""
trap 'if [ -n "$calibration_unit" ]; then systemctl --user stop "$calibration_unit"; fi' EXIT
while true; do
    trial_start=$(/usr/bin/python3 -c 'import json; from pathlib import Path; p=Path("simulation/diagnostics/hab_operational_calibration_20261029/plane_trials.json"); print(len(json.loads(p.read_text())["trials"]) if p.exists() else 0)')
    if [ "$trial_start" -ge 215 ]; then break; fi
    calibration_unit="mpt-hab-plane-batch-20261029-$trial_start"
    systemd-run --user --unit="$calibration_unit" --property=WorkingDirectory=/home/sdu/MPT \
        --property=StandardOutput=append:/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/gazebo-batch-$trial_start.log \
        --property=StandardError=append:/home/sdu/MPT/simulation/diagnostics/hab_operational_calibration_20261029/gazebo-batch-$trial_start.log \
        /bin/bash -c 'source scripts/hab_calibration_environment_20261029.sh; exec /opt/ros/noetic/bin/roslaunch mpt_simulation_bridge scout_calibration.launch'
    /usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/calibrate_hab_operational_20261029.py \
        --batch-start "$trial_start" --batch-size 6
    systemctl --user stop "$calibration_unit"
    calibration_unit=""
done
env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib CUDA_VISIBLE_DEVICES="" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    /home/sdu/miniconda3/envs/vim/bin/python -m simulation.hab_operational_calibration_20261029 fit
