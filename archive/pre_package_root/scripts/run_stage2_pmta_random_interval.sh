#!/usr/bin/env bash
set -euo pipefail

repo_root="/home/sdu/MPT"
output_dir="$repo_root/data/path_meanflow_uav_canonical_pmta_random_interval_mgda_sgd"

mkdir -p "$output_dir"
cd "$repo_root"

printf 'pmta_random_interval_started=%s\n' "$(date --iso-8601=seconds)" \
    >> "$output_dir/training.log"

exec env \
    PYTHONUNBUFFERED=1 \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    MPLCONFIGDIR=/tmp/mpt-mplconfig \
    CUDA_VISIBLE_DEVICES=0 \
    /home/sdu/miniconda3/envs/sem-map/bin/python \
    scripts/run_stage1_with_local_runtime.py \
    --workflow stage2 \
    --stage2_objective pmta_random_interval \
    --prior_checkpoint data/path_meanflow_uav_canonical_mgda_sgd/stage1_best.pth \
    --dataFolder data/stage1_combined_with_stability \
    --fileDir data/path_meanflow_uav_canonical_pmta_random_interval_mgda_sgd \
    --num_workers 4 \
    --seed 2026 \
    --mask_seed 2026 \
    --p_mask 0.5 \
    --mask_source uav \
    --stage2_epochs 7 \
    --stage2_split_seed 20260821 \
    --stage2_train_environments 240 \
    --stage2_validation_data data/stage1_combined_with_stability \
    --stage2_validation_split val \
    --stage2_validation_environments 60 \
    --stage2_validation_contexts 60 \
    --stage2_p_mask 1 \
    --stage2_lr 1e-5 \
    --stage2_batch_size 4 \
    --stage2_sources_per_context 4 \
    --stage2_grad_clip_norm 1 \
    --stage2_max_updates 50000 \
    --stage2_eval_every_updates 100 \
    --stage2_log_every_updates 100 \
    --stage2_validation_sources 16 \
    --stage2_max_regression_rate 0.05 \
    --stage2_pmta_flow_steps 4 \
    >> "$output_dir/training.log" 2>&1
