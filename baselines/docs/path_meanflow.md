# Path MeanFlow（自己的方法，接到同一张表）

当前主方法权重：

- canonical Stage 1：`data/path_meanflow_uav_canonical_mgda_sgd/stage1_best.pth`
- MGDA+SGD Stage 2 候选：`data/path_meanflow_uav_canonical_mgda_sgd/stage2_best.pth`

该 checkpoint 使用当前 UAV 扫描 mask 方案训练，训练环境划分与 Neural A* 的
`240/60` 冻结划分一致。训练时 `p_mask=0.5`，验证时使用固定 partial mask，
`p_mask=1.0`。

`data/path_meanflow/stage1_best.pth` 是旧椭圆 mask 训练所得；
`data/path_meanflow/stage2_best.pth` 又以这个旧 Stage 1 为源 checkpoint。两者只保留为
legacy diagnostic，不能代替当前方法，也不能把旧 Stage 2 和当前 Stage 1 做阶段增益比较。

2026-08-27 已修正中点 canonical + UAV mask 全链路，唯一输出目录仍为
`data/path_meanflow_uav_canonical_mgda_sgd/`。独立 24 m canonical 栅格保持 0.2 m
分辨率，训练 `32,000/32,000`、验证 `800/800` 条任务全部保留；物理 stability
查询仍在 20 m 栅格中完成。

2026-08-28，Stage 1 已完成 20 epochs，最佳 checkpoint 为 epoch 18，固定 validation
loss 为 `0.1250840`。自动进入的 Stage 2 在 update 3373 暴露出两个 mask 问题：数据集
构造遗漏 `mask_source=uav`，并且 UAV 的 Stage 2 局部障碍没有显式保护任务端点 yaw
通道。前 3373 updates 因实际使用 legacy mask 而作废。两处均已修正，原异常样本
`forest_env000014/path_19.p` 与 2-update GPU 预检通过；Stage 2 从 epoch-18
`stage1_best.pth` 重新开始，不续接作废的 `stage2_best.pth`。
修正后的 50,000-update Stage 2 已完成。所选 checkpoint 位于 update 50,000，内部
固定 validation 的 `Safe@1=46.667%`、`strict-valid=44.583%`；四项 paired
regression 均不超过冻结的 5% 上限。该结果仍是候选验证证据，不自动将 Stage 2
写入正式 Method。

评价时也走 `baselines.evaluate`，每次只采一个 source，对应 Feasible@1。
这一步的目的不是再训练，只是让自己的数字和 Hybrid A*、Uneven 来自同一套硬检查。

## 怎么跑

需要 conda 环境 `vim`，以及：

```bash
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib:$LD_LIBRARY_PATH
cd /home/sdu/MPT
python -m baselines.evaluate --method path_meanflow_stage2 \
  --checkpoint data/path_meanflow_uav_canonical_mgda_sgd/stage2_best.pth \
  --dataFolder data/stage1_combined --split val \
  --environment-list-checkpoint baselines/checkpoints/neural_astar_mpt.pth \
  --environment-list-key validation \
  --stability-map-root baselines/evaluation_assets/stability_maps \
  --environments 0 --paths-per-env 0 \
  --mask-mode partial --p_mask 1.0 --mask-seed 20260817 \
  --output baselines/evaluation_results/path_meanflow_current_stage2_frozen_validation.json
```

## 冻结 validation 全量结果

2026-08-28 使用修正后的 canonical 推理适配完成独立评估。适配器把物理 100 x 100
法向与最终 UAV mask 旋转到训练使用的 120 x 120 task frame，生成后再把轨迹旋回
物理坐标接受统一 hard check。两种方法的结果文件都显式记录
`mask_seed=20260817` 和各自 checkpoint，并逐项核对完全相同的 60 个环境、800 个
任务键。

| 指标 | Boundary-Constrained Path MeanFlow | Neural A* |
|---|---:|---:|
| Found | 100% | 100% |
| Feasible@1 | 54.375% | 0% |
| 规划区域通过 | 91.625% | 100% |
| 稳定性通过 | 89.25% | 79.5% |
| 曲率通过 | 62.125% | 1.625% |
| 端点 yaw 通过 | 100% | 1.5% |
| 平均规划时间 | 0.0138 s | 0.0471 s |
| p95 规划时间 | 0.0152 s | 0.0575 s |

该 PMTA checkpoint 相对 Neural A* 的 Feasible@1 配对增量为 `+54.375` 个百分点；以环境为
bootstrap 单位、10,000 次重采样的 95% CI 为 `[+50.49, +58.45]` 个百分点。
分域 Feasible@1 为 `dataset1=51.0%`、`desert=61.82%`、`forest=52.78%`。

原始结果分别在
`baselines/evaluation_results/path_meanflow_current_stage2_frozen_validation.json` 和
`baselines/evaluation_results/neural_astar_current_frozen_validation.json`；配对汇总在
`baselines/evaluation_results/current_stage2_neural_astar_frozen_validation_comparison.json`。
证据标签是 `validation_diagnostic_not_admitted`，不是受保护 final-test 结果。

### 旧物理帧 Stage 1 结果

2026-08-26 在与 Neural A* 完全相同的 60 个环境、800 个任务上完成评估。任务键无
遗漏或重复。

| 指标 | Path MeanFlow Stage 1 | Neural A* |
|---|---:|---:|
| Found | 100% | 100% |
| Feasible@1 | 27.5% | 0% |
| 规划区域通过 | 84.375% | 100% |
| 稳定性通过 | 82.625% | 79.5% |
| 曲率通过 | 37.5% | 1.625% |
| 端点 yaw 通过 | 100% | 1.5% |
| 平均规划时间 | 0.0115 s | 0.0474 s |
| p95 规划时间 | 0.0118 s | 0.0576 s |

Path MeanFlow 相对 Neural A* 的 Feasible@1 配对增量为 `+27.5` 个百分点；以环境为
bootstrap 单位、10,000 次重采样的 95% CI 为 `[+24.0, +31.0]` 个百分点。800 个
任务中有 220 个从 Neural A* 的不可行变为 Path MeanFlow 的可行，没有反向转换，
因为 Neural A* 本次没有严格可行任务。

分域 Feasible@1：`dataset1=28.75%`、`desert=28.64%`、`forest=23.33%`。
这些都是 validation 结果，不是受保护的最终测试结果。

该 Stage 1 来自 `data/stage1_uav_mask_retrained/` 的旧物理帧训练链，不是当前
canonical Stage 2 的直接前级 checkpoint，因此不能用两张表相减声称 Stage 2
阶段增益。

原始结果在
`baselines/evaluation_results/path_meanflow_current_stage1_frozen_validation.json`，
配对汇总在
`baselines/evaluation_results/current_stage1_neural_astar_frozen_validation_comparison.json`。
