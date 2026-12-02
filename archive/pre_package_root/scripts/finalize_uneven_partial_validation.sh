#!/usr/bin/env bash
set -euo pipefail

repo_root="/home/sdu/MPT"
results="$repo_root/baselines/evaluation_results"
merged="$results/uneven_planner_partial_observation_frozen_validation.json"
comparison="$results/current_mpt_external_baselines_frozen_validation_comparison.json"

cd "$repo_root"
while true; do
    shard_files=()
    for shard_index in 0 1 2 3 4 5 6 7; do
        shard_files+=(
            "$results/uneven_planner_partial_observation_frozen_validation.shard_${shard_index}_of_8.json"
        )
    done
    if ! /home/sdu/MPT/.venv/bin/python -c \
        'import json, pathlib, sys; raise SystemExit(0 if all(pathlib.Path(p).is_file() and json.loads(pathlib.Path(p).read_text()).get("complete") is True for p in sys.argv[1:]) else 1)' \
        "${shard_files[@]}"; then
        sleep 60
        continue
    fi
    if MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpt-mplconfig \
        /home/sdu/MPT/.venv/bin/python -m baselines.merge_evaluation_shards \
        --shards "${shard_files[@]}" \
        --output "$merged"; then
        break
    fi
    sleep 60
done

MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpt-mplconfig \
    /home/sdu/MPT/.venv/bin/python -m baselines.compare_frozen_validation \
    --neural-astar baselines/evaluation_results/neural_astar_current_frozen_validation.json \
    --mpt baselines/evaluation_results/path_meanflow_current_stage2_frozen_validation.json \
    --uneven-partial "$merged" \
    --output "$comparison"
