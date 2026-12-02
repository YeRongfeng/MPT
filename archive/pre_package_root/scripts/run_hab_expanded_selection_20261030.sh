#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd /home/sdu/MPT
source scripts/hab_calibration_environment_20261029.sh
hab_expanded_root=/home/sdu/MPT/simulation/diagnostics/hab_expanded_selection_20261030
calibration_unit=""
trap 'if [ -n "$calibration_unit" ]; then systemctl --user stop "$calibration_unit"; fi' EXIT
for hab_phase in development validation; do
    if [ "$hab_phase" = validation ] && [ ! -f "$hab_expanded_root/frozen_selection.json" ]; then
        env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib CUDA_VISIBLE_DEVICES="" \
            /home/sdu/miniconda3/envs/vim/bin/python -m simulation.expand_hab_selection_20261030 fit
    fi
    hab_phase_dir="$hab_expanded_root/$hab_phase"
    export ROS_HOME="$hab_phase_dir/ros_home"
    export ROS_LOG_DIR="$hab_phase_dir/ros_logs"
    export GAZEBO_LOG_PATH="$hab_phase_dir/gazebo_logs"
    while true; do
        trial_start=$(/usr/bin/python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1])/"trials.json"; print(len(json.loads(p.read_text())["trials"]) if p.exists() else 0)' "$hab_phase_dir")
        trial_total=$(/usr/bin/python3 -c 'import json,sys; from pathlib import Path; print(len(json.loads((Path(sys.argv[1])/"plan.json").read_text())["cases"]))' "$hab_phase_dir")
        if [ "$trial_start" -ge "$trial_total" ]; then break; fi
        calibration_unit="mpt-hab-expanded-$hab_phase-20261030-$trial_start"
        systemd-run --user --unit="$calibration_unit" --property=WorkingDirectory=/home/sdu/MPT \
            --property=StandardOutput=append:"$hab_phase_dir/gazebo-batch-$trial_start.log" \
            --property=StandardError=append:"$hab_phase_dir/gazebo-batch-$trial_start.log" \
            /bin/bash -c 'ulimit -c 0; source scripts/hab_calibration_environment_20261029.sh; export ROS_HOME="$1/ros_home"; export ROS_LOG_DIR="$1/ros_logs"; export GAZEBO_LOG_PATH="$1/gazebo_logs"; exec /opt/ros/noetic/bin/roslaunch mpt_simulation_bridge scout_calibration.launch' hab-expanded "$hab_phase_dir"
        /usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/verify_hab_wrench_20261030.py \
            --run-dir "$hab_phase_dir" --batch-start "$trial_start" --batch-size 6
        systemctl --user stop "$calibration_unit"
        calibration_unit=""
    done
done
env LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib CUDA_VISIBLE_DEVICES="" \
    /home/sdu/miniconda3/envs/vim/bin/python -m simulation.expand_hab_selection_20261030 summarize
