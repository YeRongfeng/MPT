#!/usr/bin/env bash
# Continue the user-authorized two-stage run from its completed Stage-1 best.
set -euo pipefail
cd /home/sdu/MPT
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export MPLCONFIGDIR=/tmp/mpt-forest-stage2-hab-20261102-mpl
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
ulimit -c 0
hab_dataset=/home/sdu/MPT/data/forest_hab_15_9_9p1_20261031
hab_output=/home/sdu/MPT/data/path_meanflow_forest_hab_15_9_9p1_20261101
printf '%s\n' training_stage2 > "$hab_output/PIPELINE_PHASE"
/home/sdu/miniconda3/envs/vim/bin/python -u train_flow.py \
    --workflow stage2 \
    --data_protocol legacy \
    --prior_checkpoint "$hab_output/stage1_best.pth" \
    --dataFolder "$hab_dataset" \
    --fileDir "$hab_output" \
    --num_workers 4 \
    --seed 20260821 \
    --mask_seed 20260821 \
    --mask_source uav \
    --p_mask 0.5 \
    --stage2_objective direct_endpoint \
    --stage2_use_mgda \
    --stage2_epochs 20 \
    --stage2_split_seed 20260821 \
    --stage2_train_environments 100 \
    --stage2_validation_data "$hab_dataset" \
    --stage2_validation_split val \
    --stage2_validation_environments 100 \
    --stage2_validation_contexts 100 \
    --stage2_validation_sources 16 \
    --stage2_p_mask 1.0 \
    --stage2_lr 1e-5 \
    --stage2_batch_size 4 \
    --stage2_sources_per_context 4 \
    --stage2_grad_clip_norm 1.0 \
    --stage2_max_updates 50000 \
    --stage2_eval_every_updates 100 \
    --stage2_log_every_updates 100 \
    --stage2_max_regression_rate 0.05 \
    > "$hab_output/stage2_training.log" 2>&1
printf '%s\n' completed > "$hab_output/PIPELINE_PHASE"
