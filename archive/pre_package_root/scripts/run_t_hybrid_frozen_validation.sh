#!/usr/bin/env bash
set -euo pipefail

repo_root="/home/sdu/MPT"
shard_index="${1:-0}"
shard_count="${2:-1}"
if (( shard_count < 1 || shard_index < 0 || shard_index >= shard_count )); then
    echo "invalid shard: index=$shard_index count=$shard_count" >&2
    exit 2
fi

suffix=""
if (( shard_count > 1 )); then
    suffix=".shard_${shard_index}_of_${shard_count}"
fi
output="$repo_root/baselines/evaluation_results/t_hybrid_partial_observation_frozen_validation${suffix}.json"
log="$repo_root/baselines/evaluation_results/t_hybrid_partial_observation_frozen_validation${suffix}.log"

cd "$repo_root"
set +u
source /opt/ros/noetic/setup.bash
source baselines/t_hybrid_ws/devel/setup.bash
set -u

printf 't_hybrid_partial_observation_frozen_validation_started=%s\n' \
    "$(date --iso-8601=seconds)" >> "$log"

exec env \
    PYTHONUNBUFFERED=1 \
    MPT_ROS_MASTER_PORT="$((12350 + shard_index))" \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpt-mplconfig \
    /home/sdu/MPT/.venv/bin/python -m baselines.evaluate \
    --method t_hybrid \
    --dataFolder data/stage1_combined \
    --split val \
    --environment-list-checkpoint baselines/checkpoints/neural_astar_mpt.pth \
    --environment-list-key validation \
    --stability-map-root baselines/evaluation_assets/stability_maps \
    --environments 0 \
    --paths-per-env 0 \
    --mask-mode partial \
    --p_mask 1.0 \
    --mask-seed 20260817 \
    --output "$output" \
    --resume \
    --checkpoint-every 10 \
    --task-shard-count "$shard_count" \
    --task-shard-index "$shard_index" \
    >> "$log" 2>&1
