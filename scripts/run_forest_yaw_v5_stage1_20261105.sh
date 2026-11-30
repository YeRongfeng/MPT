#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export MPLCONFIGDIR=/tmp/mpt-forest-yaw-v5-stage1-mpl
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
ulimit -c 0
yaw_dataset=/home/sdu/MPT/data/forest_hab_15_9_9p1_yaw_v5_20261104
yaw_output=/home/sdu/MPT/data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105
yaw_python=/home/sdu/miniconda3/envs/vim/bin/python
trap 'result=$?; if [ "$result" -ne 0 ]; then echo failed > "$yaw_output/PIPELINE_PHASE"; fi' EXIT
echo preflight_targets_and_gpu > "$yaw_output/PIPELINE_PHASE"
"$yaw_python" -u simulation/preflight_forest_yaw_v5_stage1_20261105.py > "$yaw_output/preflight.log" 2>&1
echo stage1_startup_and_training > "$yaw_output/PIPELINE_PHASE"
"$yaw_python" -u train_flow.py \
    --workflow stage1 \
    --data_protocol legacy \
    --stage1_target_fit constrained \
    --dataFolder "$yaw_dataset" \
    --fileDir "$yaw_output" \
    --stage1_mask_noise_mode fixed \
    --batchSize 8 \
    --num_workers 4 \
    --seed 20260821 \
    --mask_seed 20260821 \
    --mask_source uav \
    --p_mask 0.5 \
    --stage1_epochs 20 \
    --stage1_lr 1e-4 \
    > "$yaw_output/training.log" 2>&1
echo completed_stage1 > "$yaw_output/PIPELINE_PHASE"
