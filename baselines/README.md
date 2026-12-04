# Baseline reproduction

人能读的进度和每一步说明在 [`docs/PROGRESS.md`](docs/PROGRESS.md)。
当前 baseline 的完整分层见 [`docs/BASELINE_MATRIX.md`](docs/BASELINE_MATRIX.md)。

Neural A* 的原生输出是 XY 栅格路线。完整 SE(2) 对照使用同题起终位姿与车辆约束，见[对照协议](docs/FAIR_SE2_COMPARISON.md)和[开发集基线评测](../simulation/benchmarks/val_baselines/REPORT.md)。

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

Path MeanFlow weights are in `data/releases/`. The five neural-baseline checkpoints are in
`baselines/checkpoints/`. Run `python -m baselines.validate_neural_baselines` to evaluate
the neural baselines on the frozen development subset.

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
  --env-dir data/datasets/forest_dev/val/env000000 \
  --output baselines/evaluation_results/env000000.pcd
```
