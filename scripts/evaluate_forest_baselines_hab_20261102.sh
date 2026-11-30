#!/usr/bin/env bash
# Existing baselines on the completed 15:9:9.1 run's frozen validation tasks.
set -euo pipefail
cd /home/sdu/MPT
baseline_action="$1"
baseline_shard="${2:-0}"
baseline_shards="${3:-1}"
baseline_output=/home/sdu/MPT/baselines/evaluation_results/forest_hab_15_9_9p1_20261102
if [[ "$baseline_action" == t_hybrid || "$baseline_action" == uneven ]]; then
    set +u
    source /opt/ros/noetic/setup.bash
    if [[ "$baseline_action" == t_hybrid ]]; then
        source baselines/t_hybrid_ws/devel/setup.bash
        export MPT_ROS_MASTER_PORT="$((14530 + baseline_shard))"
    else
        source baselines/uneven_planner_ws/devel/setup.bash
        export MPT_ROS_MASTER_PORT="$((14630 + baseline_shard))"
    fi
    set -u
    export ROS_HOME="$baseline_output/ros_home/${baseline_action}_${baseline_shard}"
    mkdir -p "$ROS_HOME"
fi
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export MPLCONFIGDIR=/tmp/mpt-baselines-hab-20261102-mpl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
if [[ "$baseline_action" == prepare || "$baseline_action" == neural_astar ]]; then
    export CUDA_VISIBLE_DEVICES=0
else
    export CUDA_VISIBLE_DEVICES=""
fi
ulimit -c 0
baseline_args=(--output-dir "$baseline_output"
    --reference-dir simulation/diagnostics/forest_hab_15_9_9p1_offline_20261102)
if [[ "$baseline_action" == prepare || "$baseline_action" == report ]]; then
    baseline_args+=("--$baseline_action")
else
    baseline_args+=(--method "$baseline_action" --shard-index "$baseline_shard" --shard-count "$baseline_shards")
fi
exec /home/sdu/miniconda3/envs/vim/bin/python -u -m baselines.evaluate_current_forest "${baseline_args[@]}"
