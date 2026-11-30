#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
official_root="$repo_root/baselines/third_party/neural-astar"
target="$official_root/thirdparty/python"
python_bin="${PYTHON_BIN:-/home/sdu/miniconda3/envs/sem-map/bin/python}"

git -C "$official_root" submodule update --init --recursive \
  thirdparty/segmentation_models_pytorch

"$python_bin" -m pip install \
  --target "$target" \
  gin-config==0.3.0
"$python_bin" -m pip install \
  --target "$target" \
  --no-deps \
  pretrainedmodels==0.7.4 \
  efficientnet-pytorch==0.7.1 \
  timm==0.1.20

echo "Neural A* runtime prepared under $official_root/thirdparty"
