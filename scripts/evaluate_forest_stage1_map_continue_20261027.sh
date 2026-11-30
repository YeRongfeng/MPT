#!/usr/bin/env bash
# Fixed validation comparison after the authorized continuation finishes.
set -euo pipefail
cd /home/sdu/MPT
training_unit=mpt-forest-stage1-map-continue-20261027.service
while systemctl --user is-active --quiet "$training_unit"; do
    sleep 30
done
training_result=$(systemctl --user show "$training_unit" --property=Result --value)
training_status=$(systemctl --user show "$training_unit" --property=ExecMainStatus --value)
if [[ "$training_result" != success || "$training_status" != 0 ]]; then
    echo "Training did not finish successfully: result=$training_result status=$training_status"
    exit 1
fi

export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export MPLCONFIGDIR=/tmp/mpt-forest-map-continue-eval-mpl
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

exec /home/sdu/miniconda3/envs/vim/bin/python -u \
    -m simulation.evaluate_forest_stage1_comparison \
    --checkpoint previous_best=data/path_meanflow_forest_map_warmstart_20261027/stage1_epoch_004.pth \
    --checkpoint previous_last=data/path_meanflow_forest_map_warmstart_20261027/stage1_epoch_005.pth \
    --checkpoint continued_best=data/path_meanflow_forest_map_continue_20261027/stage1_best.pth \
    --checkpoint continued_last=data/path_meanflow_forest_map_continue_20261027/stage1_last.pth \
    --output-dir simulation/diagnostics/forest_map_continue_offline_20261027
