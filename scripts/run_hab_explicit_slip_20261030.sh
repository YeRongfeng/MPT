#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd /home/sdu/MPT
source scripts/hab_calibration_environment_20261029.sh
hab_slip_root=/home/sdu/MPT/simulation/diagnostics/hab_explicit_slip_20261030
hab_slip_phase=${1:?Specify development or validation}
case "$hab_slip_phase" in
    development) ;;
    validation) test -f "$hab_slip_root/frozen_selection.json" ;;
    *) exit 2 ;;
esac
hab_slip_dir="$hab_slip_root/$hab_slip_phase"
export ROS_HOME="$hab_slip_dir/ros_home"
export ROS_LOG_DIR="$hab_slip_dir/ros_logs"
export GAZEBO_LOG_PATH="$hab_slip_dir/gazebo_logs"
hab_slip_unit=""
trap 'if [ -n "$hab_slip_unit" ]; then systemctl --user stop "$hab_slip_unit"; fi' EXIT
while true; do
    hab_slip_start=$(/usr/bin/python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1])/"trials.json"; print(len(json.loads(p.read_text())["trials"]) if p.exists() else 0)' "$hab_slip_dir")
    hab_slip_total=$(/usr/bin/python3 -c 'import json,sys; from pathlib import Path; print(len(json.loads((Path(sys.argv[1])/"plan.json").read_text())["cases"]))' "$hab_slip_dir")
    if [ "$hab_slip_start" -ge "$hab_slip_total" ]; then break; fi
    hab_slip_unit="mpt-hab-slip-$hab_slip_phase-20261030-$hab_slip_start"
    systemd-run --user --unit="$hab_slip_unit" --property=WorkingDirectory=/home/sdu/MPT \
        --property=StandardOutput=append:"$hab_slip_dir/gazebo-batch-$hab_slip_start.log" \
        --property=StandardError=append:"$hab_slip_dir/gazebo-batch-$hab_slip_start.log" \
        /bin/bash -c 'ulimit -c 0; source scripts/hab_calibration_environment_20261029.sh; export ROS_HOME="$1/ros_home"; export ROS_LOG_DIR="$1/ros_logs"; export GAZEBO_LOG_PATH="$1/gazebo_logs"; exec /opt/ros/noetic/bin/roslaunch mpt_simulation_bridge scout_calibration.launch' hab-slip "$hab_slip_dir"
    /usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/measure_hab_slip_20261030.py \
        --run-dir "$hab_slip_dir" --batch-start "$hab_slip_start" --batch-size 6
    systemctl --user stop "$hab_slip_unit"
    hab_slip_unit=""
done
