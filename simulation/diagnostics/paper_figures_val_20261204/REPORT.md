# Task 19B · 统一开发场景的七方法对比

论文主对比采用冻结森林开发集的 `dynamic_partial` 场景，包含部分航拍观测和走廊内随机加入的实体障碍。各规划器使用同题的可见障碍层。主模型为 **Path MeanFlow Hybrid u15000**（`runs/stage2_hybrid_cf_curv/u15000.pth`），以 **Gate@16** 运行。观测种子为 20260821，`p_mask=1`。这些结果属于开发集验证，Stage 2 正式准入沿用既定协议。 [冻结 20 题题单](../baselines_batch2a_20261203/tasks.json) · [1,000 题开发集协议与结果](../stage2_final_val_comparison_20261204/REPORT.md) · [Stage 2 研究协议](../../../docs/research/STAGE2_RESEARCH_PROTOCOL.md)

## 七方法 × 六指标

| 方法（质量题数） | Strict 1.6 | Forb | Stab | Curv 1.6 | 放行精度 | 平均 Query (+Setup) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Uneven Planner (1.6)（20） | 1/20 | 14/20 | 11/20 | 1/20 | 7.1% | CPU 899.92 (+63,041.44) ms |
| T-Hybrid A* + Smooth（20） | 10/20 | 10/20 | 10/20 | 10/20 | 100.0% | CPU 9,814.40 (+274.38) ms |
| Neural A* + Spline（1,000） | 333/1,000 | 689/1,000 | 377/1,000 | 559/1,000 | 48.3% | CPU 621.34 (+0.20) ms¹ |
| Det. Spline + S2（1,000） | 209/1,000 | 483/1,000 | 763/1,000 | 408/1,000 | 20.9% | RTX 2060 14.94 (+5.64) ms |
| CFM-ODE (NFE=20, Gate@16)（1,000） | 124/1,000 | 126/1,000 | 125/1,000 | 127/1,000 | 97.6% | RTX 2060 133.98 (+3.57) ms |
| Spline-DDIM + Guidance (NFE=20, Gate@16)（1,000） | 355/1,000 | 362/1,000 | 374/1,000 | 381/1,000 | 93.2% | RTX 2060 239.91 (+4.94) ms |
| **Path MeanFlow (Ours, Hybrid u15k), Gate@16（1,000）** | **398/1,000** | 407/1,000 | 412/1,000 | 422/1,000 | 94.3% | **RTX 2060 11.70 (+3.23) ms** |

¹ Neural A* 的质量来自 1,000 题，延迟沿用 Batch 2A 同机 20 题 CPU 记录。表内 CPU 为 i7‑1165G7。Query 包括适用的生成、搜索、后处理与门控，采用原评测的各设备计时边界。Setup 单列在括号内，Uneven 的 Setup 包含 PCD 准备和原生建图。Uneven 使用 `max_kap=1.6` 和 `max_steer=0.394179`。Det. Spline S2 使用 u10000，DDIM 引导步长为 0.3。 [Batch 2A](../baselines_batch2a_20261203/REPORT.md) · [Task 18E 汇总](../stage2_final_val_comparison_20261204/summary.json) · [Task 19 曲率对齐](../uneven_kap16_20261204/REPORT.md)

Forb 要求路径在可见可通行区及地图边界内，Stab 要求完整三维航向场上的最小稳定裕量大于零，Curv 1.6 要求全路径峰值平面曲率 ≤ 1.6 m⁻¹。Strict 1.6 联合这三项、完整物理占用净空、端点位置与航向和有限值检查。四项通过数以该行全部请求为分母，放行精度以实际返回路径数为分母。 [共同评分器](../../../baselines/common.py) · [术语与 Visible Gate](../../../docs/research/METHOD_NOMENCLATURE.md)

## 延迟和 Strict 1.6 通过率

在同一批 20 题上，Hybrid Gate@16 和 T-Hybrid Smooth 均通过 **10/20**，其中 **4 题共同通过**。两者平均 Query 延迟分别为 **11.93 ms（RTX 2060）** 和 **9,814.40 ms（CPU）**，实测比值约 **820×**。图中的虚线前沿使用图内 1,000 题的质量点，由 Hybrid K=1（221/1,000，8.11 ms）和 Gate@16（398/1,000，11.70 ms）组成。 [固定 20 题与 1,000 题原汇总](../stage2_final_val_comparison_20261204/REPORT.md)

![Latency vs Strict 1.6](pareto_7methods_unified.png)

## 四个场景的逐方法审计

从冻结 20 题中选取四个不同地形，Hybrid Gate@16 均通过 Strict 1.6。前三题两种原生规划器均返回路径。第四题展示 T-Hybrid 搜索失败，以及确定性样条通过曲率和稳定性检查但碰撞的情形。轨迹用对应规划器的实测 XY 点绘制。DDIM 拒放和无路径的结果标在信息卡中。

![Four forest scenes with baseline trajectories](qualitative_4scenes_all_baselines.png)

表中 Clear、Forb、Stab、Curv 和 SE(2) 分别给出物理净空、可见区与边界、三维稳定性、1.6 m⁻¹ 曲率上限和端点位姿的判定。κ 为 1,001 点解析峰值，S 为最小三维稳定裕量。新增障碍列按车辆足迹审计路径是否与橙色障碍相交。无路径和拒放均计 Strict 失败，路径级量记为 —。


### env000033 / path_3

| 方法 | Strict 1.6 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Path MeanFlow (Ours) | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.384 | +0.194 | 18.00 | 否 | 11/16 |
| T-Hybrid Smooth | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.591 | +0.194 | 21.38 | 否 | — |
| Uneven Planner (1.6) | FAIL | ✓ | ✓ | ✓ | × | ✓ | 1.942 | +0.049 | 16.49 | 否 | — |
| Neural A* + Spline | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.546 | +0.194 | 16.94 | 否 | — |
| Det. Spline S2 | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.530 | +0.194 | 17.55 | 否 | — |
| Spline-DDIM + Guidance | Gate rej. | — | — | — | — | — | — | — | — | — | 0/16 |

### env000054 / path_6

| 方法 | Strict 1.6 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Path MeanFlow (Ours) | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.381 | +0.478 | 17.96 | 否 | 1/16 |
| T-Hybrid Smooth | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.562 | +0.290 | 18.95 | 否 | — |
| Uneven Planner (1.6) | FAIL | ✓ | ✓ | × | × | ✓ | 1.720 | -0.116 | 25.09 | 否 | — |
| Neural A* + Spline | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.564 | +0.405 | 16.77 | 否 | — |
| Det. Spline S2 | FAIL | × | × | ✓ | × | ✓ | 1.681 | +0.245 | 17.11 | 是 | — |
| Spline-DDIM + Guidance | Gate rej. | — | — | — | — | — | — | — | — | — | 0/16 |

### env000084 / path_4

| 方法 | Strict 1.6 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Path MeanFlow (Ours) | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.580 | +1.699 | 13.76 | 否 | 1/16 |
| T-Hybrid Smooth | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.595 | +1.699 | 14.60 | 否 | — |
| Uneven Planner (1.6) | FAIL | ✓ | ✓ | ✓ | × | ✓ | 3.305 | +1.699 | 13.20 | 否 | — |
| Neural A* + Spline | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.592 | +1.699 | 14.31 | 否 | — |
| Det. Spline S2 | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.592 | +1.699 | 13.65 | 否 | — |
| Spline-DDIM + Guidance | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.533 | +1.699 | 14.06 | 否 | 1/16 |

### env000098 / path_2

| 方法 | Strict 1.6 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Path MeanFlow (Ours) | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.287 | +0.310 | 16.30 | 否 | 2/16 |
| T-Hybrid Smooth | No path | — | — | — | — | — | — | — | — | — | — |
| Uneven Planner (1.6) | FAIL | ✓ | ✓ | ✓ | × | ✓ | 1.718 | +0.296 | 15.74 | 否 | — |
| Neural A* + Spline | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.571 | +0.331 | 16.26 | 否 | — |
| Det. Spline S2 | FAIL | × | × | ✓ | ✓ | ✓ | 1.311 | +0.297 | 15.93 | 是 | — |
| Spline-DDIM + Guidance | PASS | ✓ | ✓ | ✓ | ✓ | ✓ | 1.567 | +0.290 | 16.35 | 否 | 6/16 |

## 重放和复现

四题 × 六种方法共 24 次结果已与冻结记录逐项核对，包括返回状态、失败原因、门控可用候选数、端点、观测与各项审计判定。每条返回轨迹的 κ、S 和长度也与原记录在相对及绝对容差 `1e-4` 内一致。共绘制 21 条返回路径。DDIM 两次拒放及 T-Hybrid 一次搜索失败使用文字标记。 [重放与核对入口](replay.py) · [绘图入口](figures.py)

在仓库根目录运行以下命令。重放输出实测坐标和审计到 `runs/paper_figures_val_20261204/replays.json`，绘图读取该记录及既有开发集结果。

```bash
export TMPDIR=/home/sdu/tmp MPLCONFIGDIR=/home/sdu/tmp/matplotlib
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib MPLBACKEND=Agg
/home/sdu/miniconda3/envs/vim/bin/python -m simulation.diagnostics.paper_figures_val_20261204.replay
/home/sdu/miniconda3/envs/vim/bin/python -m simulation.diagnostics.paper_figures_val_20261204.figures
```
