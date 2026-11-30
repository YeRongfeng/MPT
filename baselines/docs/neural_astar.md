# Neural A*

## Source status

The official ICML-2021 implementation is vendored at
`baselines/third_party/neural-astar` at commit
`ff7ef1684facb451662e942aaa4978432a1cbead` (branch `icml2021`). The source
implements a trainable encoder followed by the differentiable A* search module;
it is not a one-forward path regressor.

## MPT boundary

The official data interface is a fixed-grid binary maze plus a one-hot goal map,
with a learned model checkpoint loaded by `Runner.pretrained_path`. The official
snapshot contains no checkpoint for the MPT 100x100 terrain tasks. Its declared
dependencies also target the historical PyTorch 1.5-era environment.

Therefore no random/untrained Neural A* output is treated as a baseline. The
MPT conversion is frozen in `baselines/neural_astar_data.py`: mask to binary
traversability, start/goal maps, official Moore labels, and path-map to world
coordinates. `baselines/neural_astar.py` now loads the official `NeuralAstar`
model, requires a real checkpoint, runs the official differentiable A* module,
and converts its binary path into the shared evaluator contract. It is exposed
as `--method neural_astar`.

The upstream `segmentation_models_pytorch` submodule and historical Python
dependencies remain isolated below `baselines/third_party/neural-astar`. Prepare
them with:

```bash
bash baselines/setup_neural_astar_runtime.sh
```

The PyTorch 2 runtime shim only restores the removed `torch._six.container_abcs`
symbol required by the pinned `timm==0.1.20`; it does not change the official
network or A* implementation.

## Prepared conversion

`baselines/neural_astar_data.py` provides the NumPy-only conversion and can
write the official four-array train/valid/test `.npz` layout. A two-sample
`val/env000000` export was smoke-tested in `/tmp`; it is not a trained model
or an evaluation result.

The online training adapter is `baselines/train_neural_astar.py`. It preserves
the official model, differentiable A* search, Moore labels, dilated trajectory
target, L1 loss, RMSprop optimizer, and training `Tmax=0.25`. Only the static
NPZ container is replaced. Neural A* is trained in the physical map frame with
the same accumulated UAV observation generator used by shared baseline
evaluation. Its seed follows `base_mask_seed + epoch + sample_id`; validation
keeps epoch zero fixed. This avoids freezing the augmentation or materializing
many gigabytes of repeated 100x100 labels, and it does not inherit Path
MeanFlow's task-canonical representation.

The pinned four-level VGG U-Net cannot concatenate decoder features for a
100x100 input directly. The adapter pads only the bottom and right sides to
112x112 (the next multiple of 16), marks every padded cell non-traversable,
and crops all grid outputs back to 100x100. Grid coordinates and resolution are
unchanged; no map resizing is used.

The environment split exactly reproduces the frozen Stage-1 seed `20260821`:
240 train environments (32,000 contexts) and 60 disjoint validation
environments (800 contexts). Formal mode requires all contexts and has no
same-environment fallback. An invalid or disconnected final mask is an error.

The adapter expects the MPT checkpoint at
`baselines/checkpoints/neural_astar_mpt.pth` unless `--checkpoint` is provided.
Accepted official-style payloads contain `best_state_dict`; random state dicts
and missing checkpoints fail before evaluation. A one-update CPU interface check
passed with a deliberately shortened `Tmax=0.01`; it only verified tensor
shapes, finite loss/backpropagation, and checkpoint serialization. It is not a
training result.

After a checkpoint exists, the shared smoke command is:

```bash
/home/sdu/miniconda3/envs/sem-map/bin/python -m baselines.evaluate \
  --method neural_astar \
  --checkpoint baselines/checkpoints/neural_astar_mpt.pth \
  --environments 1 \
  --paths-per-env 1
```

The 32-train-task/8-validation-task GPU preflight command is:

```bash
/home/sdu/miniconda3/envs/sem-map/bin/python -m baselines.train_neural_astar \
  --dataset-root data/stage1_combined \
  --train-environments 240 --validation-environments 60 \
  --train-tasks 32 --validation-tasks 8 \
  --batch-size 8 --num-workers 0 --max-updates 50 \
  --device cuda --preflight-only \
  --output /tmp/neural_astar_physical_preflight.pth
```

The `/tmp` checkpoint is diagnostic and must not be reported as a baseline
result. A complete training budget is selected only after its throughput,
finite-loss behavior, and peak GPU memory are known.

## 2026-08-25 physical-frame GPU preflight

The command above completed all 50 updates on an NVIDIA GeForce RTX 2060:

- diagnostic train/validation tasks: 32/8, selected only from the frozen split
- coordinate frame: `physical_map_frame`
- epochs touched: 13, exercising 13 deterministic UAV-mask seeds
- fixed validation loss: 0.0269125 (diagnostic only)
- mean optimizer-update time: 0.1578 s at batch 8
- peak allocated CUDA memory: 1,102,785,024 bytes (about 1.03 GiB)
- endpoint/mask disconnections: zero

The checkpoint and JSON summary are
`/tmp/neural_astar_physical_preflight.pth{,.json}`. The checkpoint strictly reloads into
the official model and records `preflight_only=true`. It is not copied into
`baselines/checkpoints`.

The Moore distance/policy preparation was changed from Python cell loops to an
equivalent SciPy eight-neighbor wavefront plus vectorized action selection. An
independent deque implementation matches every distance and policy cell. This
reduced measured online preparation from about 0.196 to 0.026 seconds/sample.
Two DataLoader workers were slower in the current runtime, so the formal
configuration keeps `num_workers=0`.

## Historical canonical diagnosis

The same 32/8 diagnostic subset was run for 10 updates at larger batches:

| Batch size | Mean update time | Time per sample | Peak CUDA memory |
|---:|---:|---:|---:|
| 2 | 0.1046 s | 0.0523 s | 394,353,152 B |
| 4 | 0.1124 s | 0.0281 s | 471,140,864 B |
| 8 | 0.1657 s | 0.0207 s | 1,130,089,472 B |

Batch 8 was the best tested throughput and remains below 1.1 GiB allocated
memory. These short runs were timing diagnostics, not model-selection evidence;
their validation losses are not compared. The final physical-frame preflight
above supersedes their dataset adapter.

The sweep also exposed a blocker in the current task frame. It places the start
at `(0,0)` while keeping a fixed `[-10,10]^2` canvas. For the frozen 240/60
environment split, 27,445/32,000 training trajectories (85.77%) and 683/800
validation trajectories (85.38%) leave that canvas. `geom2pix` clips an
out-of-bounds endpoint to the border, so the early support check can accept it
and vehicle-radius erosion fails later. Deterministic path fallback was useful
for a small runtime preflight but would severely bias full training toward
short tasks and must not be used as the formal protocol.

A read-only alternative audit placed the Path MeanFlow task-frame origin at the start/goal
midpoint while retaining the same rotation and 20 m canvas. The outside rates
fell to 219/32,000 (0.68%) train and 11/800 (1.38%) validation. Changing the
canonical origin or enlarging that canvas remains a separate Path MeanFlow
protocol decision. Neural A* no longer depends on it.

Formal training supports resume, validates on the fixed 800 contexts after
every epoch, and overwrites only two model files:
`baselines/checkpoints/neural_astar_mpt.pth` (best validation loss) and
`neural_astar_mpt_last.pth` (resume state). Set both task limits to zero to
enable all contexts.

## 2026-08-25 formal training

The approved 20-epoch run uses the detached user service
`mpt-neural-astar.service`, the complete frozen 32,000/800 contexts, no
DataLoader workers, the official training `Tmax=0.25`, and the local CUDA
device. Its fixed log is `baselines/checkpoints/neural_astar_training.log`.
Epochs 0--9 completed with batch size 8. The best validation loss through that
point was 0.0200076 at epoch 8; this is an intermediate training metric, not a
baseline planning result.

The initial formal command was:

```bash
/home/sdu/miniconda3/envs/sem-map/bin/python -m baselines.train_neural_astar \
  --dataset-root data/stage1_combined \
  --train-environments 240 --validation-environments 60 \
  --train-tasks 0 --validation-tasks 0 \
  --batch-size 8 --num-workers 0 --epochs 20 --device cuda \
  --output baselines/checkpoints/neural_astar_mpt.pth
```

At epoch 10, batch size 8 repeatedly exhausted the 6 GB RTX 2060. The failure
was traced to `forest_env000090/path_58`: its epoch-10 UAV mask required 2549
differentiable A* expansions, versus 70--415 for the same task under epochs
0--9 masks when checked with the epoch-9 model. The whole batch retains the
autograd graph until every task finishes, so closing desktop applications did
not provide a reliable margin.

On 2026-08-26, training was resumed from the epoch-9 last checkpoint with the
approved physical batch size 4. Mask generation, `Tmax`, learning rate, and all
other data settings remain unchanged. This is a real batch-size schedule change
and must be disclosed with the final checkpoint. The resume command is:

```bash
/home/sdu/miniconda3/envs/sem-map/bin/python -m baselines.train_neural_astar \
  --dataset-root data/stage1_combined \
  --train-environments 240 --validation-environments 60 \
  --train-tasks 0 --validation-tasks 0 \
  --batch-size 4 --num-workers 0 --epochs 20 --device cuda \
  --output baselines/checkpoints/neural_astar_mpt.pth \
  --resume baselines/checkpoints/neural_astar_mpt_last.pth
```

Service state and live progress can be inspected without starting another run:

```bash
systemctl --user status mpt-neural-astar.service --no-pager
tail -f baselines/checkpoints/neural_astar_training.log
```

The 20 epochs completed successfully on 2026-08-26 with 120,000 optimizer
updates. The selected checkpoint is epoch 13 with fixed validation loss
0.0196399; `neural_astar_mpt_last.pth` records epoch 19. Training completion
does not by itself establish a planning result.

The first shared-evaluator smoke used
`dataset1/val/env000000/path_0` with the partial UAV mask. Neural A* found a
path after 78 expansions in 2.79 seconds. It passed planning support but failed
stability, curvature, and endpoint-yaw checks: minimum stability margin was
-0.40, maximum curvature was 7.89, and start/goal yaw errors were 2.60/2.73
radians. The record is
`baselines/evaluation_results/neural_astar_dataset1_val_partial_smoke.json`.
This single task validates the interface only; it is not a full baseline
result.

## Frozen validation evaluation

The shared evaluator read the checkpoint's frozen `environment_split.validation`
list rather than selecting a directory prefix. It covered 60 environments and
800 unique tasks with no omissions or duplicates. The 40 missing desert/forest
stability maps were generated under
`baselines/evaluation_assets/stability_maps`; the external uneven-planner
dataset remained read-only.

The aggregate validation result is:

| Metric | Result |
|---|---:|
| Found | 100% |
| Planning-support pass | 100% |
| Stability pass | 79.5% |
| Curvature pass | 1.625% |
| Endpoint-yaw pass | 1.5% |
| Feasible@1 | 0% |
| Mean planning time | 0.0471 s |
| P95 planning time | 0.0575 s |

Stability pass rates by domain were 78.0% for dataset1, 100% for desert, and
57.78% for forest. Curvature and endpoint yaw, not path finding or planning
support, are the dominant reasons strict feasibility is zero. The audited rerun
records `mask_seed=20260817` and the exact planner checkpoint in
`baselines/evaluation_results/neural_astar_current_frozen_validation.json`.
This is a validation result and must not be presented as protected final-test
evidence.
