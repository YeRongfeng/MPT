#!/usr/bin/env bash
# User-authorized offline evaluation of the completed 15:9:9.1 run.
set -euo pipefail
cd /home/sdu/MPT
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export MPLCONFIGDIR=/tmp/mpt-forest-hab-offline-20261102-mpl
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
ulimit -c 0
exec /home/sdu/miniconda3/envs/vim/bin/python -u \
    -m simulation.evaluate_forest_stage1_comparison \
    --reference-checkpoint data/path_meanflow_forest_hab_15_9_9p1_20261101/stage2_best.pth \
    --output-dir simulation/diagnostics/forest_hab_15_9_9p1_offline_20261102
