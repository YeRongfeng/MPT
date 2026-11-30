#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
method="$1"
shard_index="${2:-0}"
shard_count="${3:-1}"
set +u
source /opt/ros/noetic/setup.bash
if [[ "$method" == t_hybrid ]]; then
    source baselines/t_hybrid_ws/devel/setup.bash
    export MPT_ROS_MASTER_PORT="$((13500 + shard_index))"
elif [[ "$method" == uneven ]]; then
    source baselines/uneven_planner_ws/devel/setup.bash
    export MPT_ROS_MASTER_PORT="$((13600 + shard_index))"
else
    echo "Expected t_hybrid or uneven" >&2
    exit 2
fi
set -u
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib:$LD_LIBRARY_PATH
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/mpt-current-baselines-mpl
export CUDA_VISIBLE_DEVICES=""
exec /home/sdu/miniconda3/envs/vim/bin/python -u -m baselines.evaluate_current_forest \
    --method "$method" --shard-index "$shard_index" --shard-count "$shard_count" "${@:4}"
