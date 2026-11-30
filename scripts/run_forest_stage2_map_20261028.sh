#!/usr/bin/env bash
# Endpoint physical cost + MGDA from the completed recovery Stage-1 epoch9 best.
set -euo pipefail
cd /home/sdu/MPT
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export MPLCONFIGDIR=/tmp/mpt-forest-stage2-map-mpl
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
ulimit -c 0

exec /home/sdu/miniconda3/envs/vim/bin/python -u train_flow.py \
    --workflow stage2 \
    --stage2_objective direct_endpoint \
    --stage2_use_mgda \
    --data_protocol legacy \
    --prior_checkpoint data/path_meanflow_forest_map_continue_20261027/stage1_epoch_009.pth \
    --dataFolder data/forest \
    --fileDir data/path_meanflow_forest_map_stage2_20261028 \
    --num_workers 4 \
    --seed 20260821 \
    --mask_seed 20260821 \
    --p_mask 0.5 \
    --mask_source uav \
    --stage2_epochs 20 \
    --stage2_split_seed 20260821 \
    --stage2_train_environments 100 \
    --stage2_validation_data data/forest \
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
    --stage2_max_regression_rate 0.05
