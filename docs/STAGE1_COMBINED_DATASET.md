# Combined Stage 1 dataset

The requested Stage 1 run uses a symlinked view at
`data/stage1_combined`. Source environments are not copied or modified:

- `data/dataset1`
- `/home/sdu/uneven_planner/dataset/public_terrain_20m/desert`
- `/home/sdu/uneven_planner/dataset/public_terrain_20m/forest`

Environment names are prefixed (`dataset1_env*`, `desert_env*`, and
`forest_env*`) so identical numeric names cannot collide. The generated
`combined_manifest.json` records the source roots and contains 300 environments
in each split. The frozen Stage 1 request is:

- split seed: `20260821`
- training environments: `240`
- validation environments: `60`
- source distribution: dataset1 `80/20`, desert `78/22`, forest `82/18`
- loader contexts: `32,000` train paths and `800` validation paths

## 2026-08-27 canonical retraining

The current run uses the stability-map overlay
`data/stage1_combined_with_stability` and the same frozen `240/60`
environment split. Task-frame coordinates are centered at the start/goal
midpoint and aligned with the start-to-goal chord. The model-facing raster is
`24 m x 24 m` at `120 x 120`, preserving the physical `0.2 m` resolution.
Rotated padding is represented by `support_valid`; it is not eroded as though
it were an obstacle. Source obstacle masks and UAV observation/obstacle masks
are converted to vehicle configuration space separately and then intersected
with that support.

No physical task is filtered to accommodate canonicalization. The frozen
selection retains all `32,000/32,000` training and `800/800` validation paths.
The launch records this policy in
`data/path_meanflow_uav_canonical_mgda_sgd/canonical_sample_policy.json`.
Stability maps remain `20 m x 20 m`, `100 x 100` physical fields and are queried
after inverse-transforming the generated trajectory.

A real batch-8 Stage 1 MeanFlow loss/JVP backward preflight passed on the local
RTX 2060. Peak allocated/reserved CUDA memory was approximately
`1.01/1.41 GiB`; no batch-size reduction is required by the canonical raster.
A real direct-cost backward preflight also passed with a `120 x 120` canonical
mask and a separate `100 x 100 x 36` physical stability field.

The active output directory is only
`data/path_meanflow_uav_canonical_mgda_sgd`. It first trains Stage 1 for 20
epochs with the current UAV mask and then starts the approved MGDA + plain SGD
Stage 2 candidate for at most 50,000 updates. The earlier filtered run was
stopped and is invalid. A subsequent run completed epoch-0 optimization but
failed before checkpointing because a representation diagnostic compared
canonical yaw with physical yaw. After fixing that frame mismatch, the same
service restarted from scratch at 2026-08-27 18:16 CST. This records execution
state only, not a completed result. After epoch 3, the service was intentionally
stopped to remove the single-process input bottleneck. A shared epoch state now
propagates `base_mask_seed + epoch` into four persistent workers; exact real-mask
checks passed for epochs 3 and 4. The service resumed from the completed epoch-3
checkpoint at 22:26 CST. A real update preflight measured `2.19` and `2.99`
updates/s for 2 and 4 workers respectively, so the frozen run uses 4 workers.

The intended launch command is:

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
MPLCONFIGDIR=/tmp/mpt-mplconfig \
/home/sdu/miniconda3/envs/sem-map/bin/python \
  scripts/run_stage1_with_local_runtime.py \
  --workflow stage1 \
  --dataFolder data/stage1_combined \
  --fileDir data/stage1_uav_mask_retrained \
  --batchSize 16 \
  --num_workers 4 \
  --seed 20260821 \
  --mask_seed 20260821 \
  --stage1_split_seed 20260821 \
  --stage1_train_environments 240 \
  --stage1_val_environments 60 \
  --stage1_epochs 20 \
  --mask_source uav
```

The Codex sandbox may not expose the host CUDA device even when the machine has
a GPU. The full command therefore remains the reproducible host-side launch;
the current partial run is in `data/stage1_uav_mask_retrained`, while the
one-epoch audit checkpoint is in `data/stage1_uav_mask_retrained_probe`. Both
record `--mask_source uav`; neither changes the source terrain directories.

## Stability-map overlay

The source desert and forest environments are symlinked from
`/home/sdu/uneven_planner`, so their source directories are read-only inputs for
this repository. The existing precomputation tool
`tools/data/generate_stability_maps.py` was run against the local overlay
`data/stage1_combined_with_stability`; it reused the 200 dataset1 caches and
generated 400 desert/forest train/val caches locally. No files were written to
the external uneven-planner dataset.

For visualization with the same validity diagnostics, use the overlay as the
dataset root and request multiple samples per path:

```bash
.../python vis_dit.py \
  --workflow stage1 \
  --checkpoint data/stage1_uav_mask_retrained/stage1_best.pth \
  --dataset_root data/stage1_combined_with_stability \
  --mask_source uav \
  --num_samples 8
```
