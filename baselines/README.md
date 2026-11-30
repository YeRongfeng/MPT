# Baseline reproduction

人能读的进度和每一步说明在 [`docs/PROGRESS.md`](docs/PROGRESS.md)。
当前 baseline 的完整分层见 [`docs/BASELINE_MATRIX.md`](docs/BASELINE_MATRIX.md)。

2026-11-24 比较口径修正：当前原版 Neural A* 适配器只解 XY 栅格路线，不接收指定起终航向。其禁行、稳定性等部分指标不能直接用于给完整 SE(2) 车辆规划任务排名；也不能用其航向/曲率失败直接证明车辆规划优势。新增[相同车辆约束的对照协议](docs/FAIR_SE2_COMPARISON_20261124.md)及[已完成的 100 任务适配诊断](evaluation_results/matched_se2_20261124_r2/REPORT.md)。该诊断给两个前端相同的连续路径拟合与物理修正机会，结果必须标为“前端＋共用车辆路径后端”，不冒充原生 Neural A*，不替代后续原生 SE(2) 基线比较。

## Repository boundary

All baseline adapters, vendored source snapshots, ROS launch/configuration
files, build directories, logs, and evaluation outputs belong under this
`baselines/` directory. External workspaces such as
`/home/sdu/uneven_planner` and
`/home/sdu/reference_project/gaofei_uneven_planner_ws/uneven_planner` are
read-only reference sources; baseline work must not edit them in place.

External planners are evaluated with the same hard checker as Path MeanFlow
(`trajectory_validity_metrics`): planning-support, stability, curvature, and
endpoint yaw. Timeout and no-path count as infeasible.

The current Path MeanFlow checkpoints are under
`data/path_meanflow_uav_canonical_mgda_sgd/`. The older
`data/stage1_uav_mask_retrained/stage1_best.pth` has a frozen validation result
but uses the previous physical-frame protocol, so it is not the direct Stage 1
ablation for the current PMTA checkpoint. Checkpoints under `data/path_meanflow/`
use the still older ellipse-mask protocol and remain legacy diagnostics.

## Status

| Method | Role | Status |
|---|---|---|
| T-Hybrid A* | Search baseline（主表用这个） | 官方 ROS 节点，入口 `t_hybrid` |
| Uneven Planner | Search + trajectory optimization baseline | 旧 full-observation 800-task 结果因空地图缓存绕过 PCD 构图而作废；partial point-cloud 冻结评估正在运行 |
| Boundary-Constrained Path MeanFlow | 本文方法 | PMTA checkpoint 的冻结 800-task validation 为 Feasible@1=54.375%，证据仍为 validation candidate |
| Neural A* | Test-time learned search baseline | 20-epoch 训练和冻结 60 环境/800 任务 validation 评估已完成；Found=100%，Feasible@1=0%，见 [`docs/neural_astar.md`](docs/neural_astar.md) |
| Kicki neural B-spline | Neural B-spline vehicle-path baseline | 官方 `bspline` 源码已固定；MPT 输入适配与 checkpoint 待定，见 [`docs/kicki.md`](docs/kicki.md) |
| MPD | Multi-step generative baseline | 官方 `mpd-splines-public` 源码已固定；IsaacGym/模型与 MPT 适配待定，见 [`docs/mpd.md`](docs/mpd.md) |

The Uneven Planner baseline must re-run the upstream ROS planner on the
matched map and start/goal task; it must not read stored expert paths as its
answer.

## Smoke

```bash
source /opt/ros/noetic/setup.bash
# first time: catkin_make in baselines/t_hybrid_ws (see docs/hybrid_astar.md)
.venv/bin/python -m unittest tests.test_t_hybrid
.venv/bin/python -m baselines.evaluate --method t_hybrid --environments 1 --paths-per-env 1
```

Elevation grids can be exported with:

```bash
python3 -m baselines.export_elevation_pcd \
  --env-dir data/dataset1/val/env000000 \
  --output baselines/evaluation_results/env000000.pcd
```
