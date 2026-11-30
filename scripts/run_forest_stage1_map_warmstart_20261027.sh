#!/usr/bin/env bash
# Five-epoch full-data recovery from the map-dependent constrained Stage 1.
set -euo pipefail
cd /home/sdu/MPT
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export MPLCONFIGDIR=/tmp/mpt-forest-map-warmstart-mpl
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
ulimit -c 0

exec /home/sdu/miniconda3/envs/vim/bin/python -u train_flow.py \
    --workflow stage1 \
    --data_protocol legacy \
    --stage1_target_fit constrained \
    --dataFolder data/forest \
    --fileDir data/path_meanflow_forest_map_warmstart_20261027 \
    --stage1_init_checkpoint data/path_meanflow_forest_constrained_20261022/stage1_best.pth \
    --stage1_mask_noise_mode fixed \
    --stage1_save_epoch_checkpoints \
    --batchSize 8 \
    --num_workers 4 \
    --seed 20260821 \
    --mask_seed 20260821 \
    --mask_source uav \
    --p_mask 0.5 \
    --stage1_epochs 5 \
    --stage1_lr 1e-4
