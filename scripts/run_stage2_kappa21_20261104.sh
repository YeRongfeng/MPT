#!/usr/bin/env bash
set -euo pipefail
cd /home/sdu/MPT
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpt-stage2-kappa21-20261104
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
ulimit -c 0
exec /home/sdu/miniconda3/envs/vim/bin/python -u -m simulation.train_stage2_kappa21_20261104
