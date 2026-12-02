#!/usr/bin/env bash
set -euo pipefail

repo_root="/home/sdu/MPT"
results="$repo_root/baselines/evaluation_results"
t_hybrid="$results/t_hybrid_partial_observation_frozen_validation.json"
comparison="$results/current_mpt_external_baselines_with_t_hybrid_frozen_validation_comparison.json"

cd "$repo_root"
/home/sdu/MPT/.venv/bin/python -c \
    'import json, pathlib, sys; p=json.loads(pathlib.Path(sys.argv[1]).read_text()); raise SystemExit(0 if p.get("complete") is True and len(p.get("records", [])) == 800 else 1)' \
    "$t_hybrid"

MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpt-mplconfig \
    /home/sdu/MPT/.venv/bin/python -m baselines.compare_frozen_validation \
    --neural-astar baselines/evaluation_results/neural_astar_current_frozen_validation.json \
    --mpt baselines/evaluation_results/path_meanflow_current_stage2_frozen_validation.json \
    --uneven-partial baselines/evaluation_results/uneven_planner_partial_observation_frozen_validation.json \
    --t-hybrid "$t_hybrid" \
    --output "$comparison"
