#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/mpt-hab-cap20-plan-mpl
export CUDA_VISIBLE_DEVICES=0
exec /home/sdu/miniconda3/envs/vim/bin/python -u -m simulation.plan_current_cap20 \
    --method path_meanflow \
    --run-dir simulation/ros_ws/runtime/forest_hab_15_9_9p1_cap20_20261102 \
    --checkpoint data/path_meanflow_forest_hab_15_9_9p1_20261101/stage2_best.pth
