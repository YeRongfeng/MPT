# Task 20 · CA20 独立测试

100 地形严格配对中，最高 Strict 1.6 为 **20/100**（Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16)）。在覆盖 1,000 题的方法中，最高为 **228/1,000**（Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16)）。Hybrid 的首个源在 Test-B 通过 **149/1,000**，Gate@16 放行后通过 **189/1,000**。

测试集包含 100 个互不重叠的加州陡坡森林地形，每个地形有 10 个冻结 SE(2) 请求。正式主对比使用 `Test-B` 的动态部分观测。所有规划器从保存的任务端点和 Studio 冻结观测派生输入，观测生成不读取参考轨迹。`mask_seed=source_seed=20261202`，`p_mask=1.0`，`require_trajectory_clear=false`，附加障碍为 `corridor_dynamic`。保持开发阶段锁定的权重和超参数。 [数据集冻结记录](dataset/REPORT.md) · [评估入口](evaluate.py) · [完整摘要](summary.json)

## Table III-A · 七方法严格配对，100 地形

每个地形使用 `path_0`。所有质量指标均来自这 100 个相同请求。

| 方法 | Strict 1.6 | Forb | Stab | Curv 1.6 | Prec. | 平均 Query (+Setup), ms |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Path MeanFlow Hybrid 15000 updates (Ours), Gate@16 | 19/100 | 24/100 | 19/100 | 24/100 | 79.2% | RTX 2060 17.86 (+2.63) |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | 20/100 | 29/100 | 20/100 | 29/100 | 69.0% | RTX 2060 314.73 (+5.10) |
| CFM-ODE (NFE=20, Gate@16) | 15/100 | 17/100 | 15/100 | 17/100 | 88.2% | RTX 2060 147.71 (+2.45) |
| Det. Spline + S2 (10000 updates, CNP-B) | 14/100 | 32/100 | 38/100 | 51/100 | 14.4% | RTX 2060 9.86 (+1.85) |
| Neural A* + Spline Fit | 6/100 | 29/100 | 7/100 | 27/100 | 17.1% | CPU 705.34 (+0.18) · 20 题 |
| Uneven Planner (1.6) | 16/100 | 26/100 | 18/100 | 18/100 | 51.6% | CPU 249.68 (+65,716.18) |
| T-Hybrid A* + Smooth | 1/100 | 2/100 | 2/100 | 1/100 | 50.0% | CPU 704.94 (+638.10) |

## Table III-B · 五方法全量扩展，1,000 题

全量覆盖全部 100 地形的 10 个任务。Strict 1.6 后的区间为按地形抽样的 95% bootstrap 区间。两项原生规划器使用 III-A 的覆盖范围。

| 方法 | Strict 1.6 [95% CI] | Forb | Stab | Curv 1.6 | Prec. | 平均 Query (+Setup), ms |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Path MeanFlow Hybrid 15000 updates (Ours), Gate@16 | 189/1,000 [15.10, 22.90]% | 243/1,000 | 192/1,000 | 246/1,000 | 76.8% | RTX 2060 17.64 (+2.58) |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | 228/1,000 [18.70, 27.00]% | 309/1,000 | 235/1,000 | 317/1,000 | 71.9% | RTX 2060 311.45 (+5.03) |
| CFM-ODE (NFE=20, Gate@16) | 150/1,000 [10.90, 19.40]% | 176/1,000 | 152/1,000 | 178/1,000 | 84.3% | RTX 2060 145.49 (+2.41) |
| Det. Spline + S2 (10000 updates, CNP-B) | 143/1,000 [10.30, 18.60]% | 301/1,000 | 360/1,000 | 560/1,000 | 14.9% | RTX 2060 9.78 (+1.83) |
| Neural A* + Spline Fit | 80/1,000 [5.80, 10.40]% | 333/1,000 | 111/1,000 | 304/1,000 | 19.4% | CPU 705.34 (+0.18) · 20 题 |
| Uneven Planner (1.6) | — | — | — | — | — | 见 III-A |
| T-Hybrid A* + Smooth | — | — | — | — | — | 见 III-A |

Forb 要求通过冻结可见可通行区和安全边界，Stab 要求完整 36 航向稳定性场的最小裕量大于零，Curv 1.6 采用 1,001 点解析平面曲率上限 1.6 m⁻¹。Strict 1.6 联合这三项、静态 PCSEG 和附加障碍的完整净空、有限值及端点位姿。拒放、无路径和超时计入各列的请求分母。Prec. 以实际返回路径为分母。Visible Gate 以可见法向和 598 个可见性检查点选路，完整稳定性场只参与离线审计。 [共同评分器](../../../baselines/common.py) · [Visible Gate](../../../path_meanflow/inference/visible_gate.py) · [术语](../../../docs/research/METHOD_NOMENCLATURE.md)

DDIM 表项中的 η 是锁定的可见引导步长。 [DDIM 推理实现](../../../baselines/neural_baselines.py)

### Hybrid 相对其他方法的配对差

每次重复有放回地抽 100 个地形，保留每个地形在该队列内的全部题。各方法共享同一组地形索引。区间取 10,000 次重复的第 2.5 和 97.5 百分位，单位为百分点。各列绝对区间与配对差区间均在 `summary.json`。

| 对照 | 100 地形 ΔStrict [95% CI], pp | 1,000 题 ΔStrict [95% CI], pp |
| --- | ---: | ---: |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | -1.00 [-6.00, +3.00] | -3.90 [-5.90, -1.80] |
| CFM-ODE (NFE=20, Gate@16) | +4.00 [-0.02, +9.00] | +3.90 [+2.20, +5.70] |
| Det. Spline + S2 (10000 updates, CNP-B) | +5.00 [+0.00, +10.00] | +4.60 [+2.80, +6.40] |
| Neural A* + Spline Fit | +13.00 [+6.00, +20.00] | +10.90 [+7.50, +14.50] |
| Uneven Planner (1.6) | +3.00 [-3.00, +9.00] | — |
| T-Hybrid A* + Smooth | +18.00 [+11.00, +26.00] | — |

### 计时口径

- 四个 GPU 方法使用 RTX 2060，Query 经 CUDA 同步，含模型前向、解码、适用的引导和门控。Setup 含模型输入准备，DDIM 还含可见距离场。通用观测生成、模型加载和离线物理审计在计时之外。CUDA 评估时同机运行了原生规划分片。
- Neural A* 的质量来自四进程全量评估。III-A、III-B 和图中使用另行测量的 20 题单线程 CPU 延迟。其余四个学习方法在相同 20 题测 CPU，题单为 `env000000..env000019/path_0`。CPU 为 Intel Core i7‑1165G7。
- 在输入准备阶段就判定无法请求推理或搜索时，Query 记为 0，已耗时间计入 Setup。
- Uneven 的 Setup 为可见 PCD 导出与原生 SO(2) 建图，Query 为原生搜索与 ALM 优化阶段的墙钟。单题 ROS 超过 180 s 时记失败。日志缺失的阶段保留为空，相关均值显示测到的题数。T-Hybrid 的 Setup 为文件导出，Query 为原生 CLI 调用和后续样条拟合。两种原生规划器各用四分片并行，所报延迟是在该并行负载下的逐题墙钟。
- T-Hybrid 原适配器可返回安全折线。在出现折线回退时，共同评分器将切向不连续判为曲率失败，采样峰值只作描述。Uneven 和拟合路径使用原生曲线的解析导数。

- Uneven Planner (1.6) 返回 31/100 条路径，超时 0/100，折线回退 0/100。
- T-Hybrid A* + Smooth 返回 2/100 条路径，超时 0/100，折线回退 0/100。

| 方法 | 平均 Query ms | p50 ms | p95 ms | 平均 Setup ms |
| --- | ---: | ---: | ---: | ---: |
| Path MeanFlow Hybrid 15000 updates (Ours), Gate@16 | 187.48 | 186.74 | 191.68 | 1.19 |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | 3,230.25 | 3,229.97 | 3,238.01 | 2.56 |
| CFM-ODE (NFE=20, Gate@16) | 3,107.16 | 3,105.47 | 3,129.28 | 1.29 |
| Det. Spline + S2 (10000 updates, CNP-B) | 63.90 | 63.61 | 64.96 | 1.30 |
| Neural A* + Spline Fit | 705.34 | 510.60 | 2,237.85 | 0.18 |

![CA20 Test-B 七方法延迟对 Strict 1.6](ca20_pareto_7methods.png)

实心点对应 1,000 题，空心点对应 100 地形严格配对。Hybrid 同时标出 K=1 和 Gate@16 两个运行点。每条前沿只使用对应队列内的点。图的横轴为 Query，Uneven 的 Setup 单独标注。

## 表 2 · Stage 2、提案预算与全观测参考

### Stage 2 锁定权重消融，Test-B 1,000 题

12500 updates 两个单因素权重与同训练更新数的发布权重 `forest_stage2_balanced.pth` 配对，15000 updates 两个联合权重与 `forest_stage2_strict_curv.pth` 配对。各比较固定相同题目、观测、源提案和推理档位。ΔStrict 的地形配对区间单位为百分点。结果用于报告独立测试表现，Stage 2 论文准入沿用开发验证协议。 [既有开发对照](../val_stage2_ablation/factorial/REPORT.md) · [Stage 2 研究协议](../../../docs/research/STAGE2_RESEARCH_PROTOCOL.md)

Hybrid 相对同更新数 Baseline 的 Strict 1.6 配对差，K=1 为 +0.10 pp（95% CI [-1.30, +1.60]），Gate@16 为 -0.90 pp（95% CI [-2.20, +0.40]）。

| 权重 | 推理 | Found | Forb | Stab | Curv 1.6 | Strict 1.6 | Prec. | ΔStrict [95% CI], pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 10000 updates | K=1 | 958/1,000 | 312/1,000 | 338/1,000 | 435/1,000 | 111/1,000 | 11.6% | — |
| Baseline 10000 updates | Gate@16 | 241/1,000 | 233/1,000 | 189/1,000 | 241/1,000 | 185/1,000 | 76.8% | — |
| Baseline 12500 updates | K=1 | 958/1,000 | 306/1,000 | 341/1,000 | 475/1,000 | 133/1,000 | 13.9% | — |
| Baseline 12500 updates | Gate@16 | 238/1,000 | 234/1,000 | 191/1,000 | 238/1,000 | 188/1,000 | 79.0% | — |
| Baseline 15000 updates | K=1 | 958/1,000 | 311/1,000 | 351/1,000 | 517/1,000 | 148/1,000 | 15.4% | — |
| Baseline 15000 updates | Gate@16 | 242/1,000 | 239/1,000 | 201/1,000 | 242/1,000 | 198/1,000 | 81.8% | — |
| CF-Only 12500 updates | K=1 | 958/1,000 | 325/1,000 | 281/1,000 | 376/1,000 | 116/1,000 | 12.1% | -1.70 [-2.90, -0.50] |
| CF-Only 12500 updates | Gate@16 | 225/1,000 | 220/1,000 | 173/1,000 | 225/1,000 | 167/1,000 | 74.2% | -2.10 [-3.70, -0.40] |
| CurvMargin-Only 12500 updates | K=1 | 958/1,000 | 302/1,000 | 338/1,000 | 558/1,000 | 131/1,000 | 13.7% | -0.20 [-1.50, +1.10] |
| CurvMargin-Only 12500 updates | Gate@16 | 244/1,000 | 241/1,000 | 197/1,000 | 244/1,000 | 194/1,000 | 79.5% | +0.60 [-0.70, +1.90] |
| Full (2-Pair) 15000 updates | K=1 | 958/1,000 | 312/1,000 | 289/1,000 | 509/1,000 | 129/1,000 | 13.5% | -1.90 [-3.30, -0.60] |
| Full (2-Pair) 15000 updates | Gate@16 | 236/1,000 | 232/1,000 | 175/1,000 | 236/1,000 | 170/1,000 | 72.0% | -2.80 [-4.50, -1.10] |
| Hybrid (1P+2D) 15000 updates | K=1 | 958/1,000 | 317/1,000 | 313/1,000 | 554/1,000 | 149/1,000 | 15.6% | +0.10 [-1.30, +1.60] |
| Hybrid (1P+2D) 15000 updates | Gate@16 | 246/1,000 | 243/1,000 | 192/1,000 | 246/1,000 | 189/1,000 | 76.8% | -0.90 [-2.20, +0.40] |

### Hybrid 15000 updates 嵌套提案预算，Test-B 1,000 题

质量使用一批 16 个提案的前缀。K=1 直接返回首个提案，K≥2 通过 Visible Gate 决定放行和选路。Oracle Safe@K 统计前 K 个提案中至少有一条通过完整离线审计的请求。各档延迟实测对应 K 的推理，CPU 使用同一固定 20 题。

| K | Found | Strict 1.6 | Prec. | Oracle Safe@K | RTX 2060 ms | CPU ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 958/1,000 | 149/1,000 | 15.6% | 149/1,000 | 12.93 | 61.34 |
| 2 | 197/1,000 | 161/1,000 | 81.7% | 180/1,000 | 14.43 | 70.02 |
| 4 | 213/1,000 | 165/1,000 | 77.5% | 190/1,000 | 14.27 | 90.71 |
| 8 | 230/1,000 | 181/1,000 | 78.7% | 211/1,000 | 14.96 | 125.35 |
| 16 | 246/1,000 | 189/1,000 | 76.8% | 226/1,000 | 17.64 | 187.48 |

### Test-C 全观测参考，100 地形

对同一批 `path_0` 请求提供完整观测，采用 Test-C 冻结设置，无新增障碍。这个参考同时改变观测完整性与附加障碍条件。

| 观测 | 推理 | Found | Strict 1.6 | Prec. | Oracle | RTX 2060 Query ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Test-B 同题子集 | K=1 | 97/100 | 16/100 | 16.5% | 16/100 | 13.20 |
| Test-B 同题子集 | Gate@16 | 24/100 | 19/100 | 79.2% | 21/100 | 17.86 |
| Test-C | K=1 | 99/100 | 32/100 | 32.3% | 32/100 | 9.03 |
| Test-C | Gate@16 | 57/100 | 48/100 | 84.2% | 54/100 | 15.83 |

## 四个加州陡坡场景

四个场景来自 III-A 同题子集。图使用逐题缓存中的实测 XY。前两图涵盖 T-Hybrid 返回路径的两题。后两图分别展示 Hybrid 的门控拒放和放行后稳定性失败，同题均有其他方法通过。无路径、拒放与超时在卡片上标明，κ 为峰值曲率，S 为完整航向场最小稳定裕量。

![CA20 四地形六方法实测轨迹](ca20_4scenes_all_baselines.png)

### env000039 / path_0

| 方法 | Strict 审计 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 撞新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| Path MeanFlow Hybrid 15000 updates (Ours), Gate@16 | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 0.922 | 0.118 | 10.433 | 否 | 9/16 |
| T-Hybrid A* + Smooth | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.549 | 0.463 | 11.573 | 否 | — |
| Uneven Planner (1.6) | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.162 | 0.018 | 10.395 | 否 | — |
| Neural A* + Spline Fit | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.548 | 0.338 | 10.594 | 否 | — |
| Det. Spline + S2 (10000 updates, CNP-B) | Collision | × | × | ✓ | ✓ | ✓ | 1.002 | 0.164 | 10.423 | 是 | — |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.176 | 0.556 | 10.672 | 否 | 12/16 |

### env000015 / path_0

| 方法 | Strict 审计 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 撞新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| Path MeanFlow Hybrid 15000 updates (Ours), Gate@16 | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.375 | 1.946 | 7.848 | 否 | 2/16 |
| T-Hybrid A* + Smooth | Curvature | ✓ | ✓ | ✓ | × | ✓ | 1.632 | 1.946 | 8.933 | 否 | — |
| Uneven Planner (1.6) | Curvature | ✓ | ✓ | ✓ | × | ✓ | 1.818 | 1.946 | 10.936 | 否 | — |
| Neural A* + Spline Fit | No path | — | — | — | — | — | — | — | — | — | — |
| Det. Spline + S2 (10000 updates, CNP-B) | Curvature | ✓ | ✓ | ✓ | × | ✓ | 1.704 | 1.946 | 7.711 | 否 | — |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.570 | 1.946 | 9.863 | 否 | 3/16 |

### env000040 / path_0

| 方法 | Strict 审计 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 撞新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| Path MeanFlow Hybrid 15000 updates (Ours), Gate@16 | Gate rejected | — | — | — | — | — | — | — | — | — | 0/16 |
| T-Hybrid A* + Smooth | No path | — | — | — | — | — | — | — | — | — | — |
| Uneven Planner (1.6) | Stability + Curvature | ✓ | ✓ | × | × | ✓ | 14.656 | -0.049 | 19.947 | 否 | — |
| Neural A* + Spline Fit | Stability | ✓ | ✓ | × | ✓ | ✓ | 1.579 | -0.134 | 17.243 | 否 | — |
| Det. Spline + S2 (10000 updates, CNP-B) | Stability | ✓ | ✓ | × | ✓ | ✓ | 1.486 | -0.007 | 16.207 | 否 | — |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.418 | 0.143 | 16.581 | 否 | 2/16 |

### env000077 / path_0

| 方法 | Strict 审计 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 撞新增障碍 | Gate 候选 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| Path MeanFlow Hybrid 15000 updates (Ours), Gate@16 | Stability | ✓ | ✓ | × | ✓ | ✓ | 1.234 | -0.086 | 7.064 | 否 | 15/16 |
| T-Hybrid A* + Smooth | No path | — | — | — | — | — | — | — | — | — | — |
| Uneven Planner (1.6) | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 0.156 | 0.157 | 6.961 | 否 | — |
| Neural A* + Spline Fit | No path | — | — | — | — | — | — | — | — | — | — |
| Det. Spline + S2 (10000 updates, CNP-B) | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 0.415 | 0.131 | 6.993 | 否 | — |
| Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16) | Pass | ✓ | ✓ | ✓ | ✓ | ✓ | 1.260 | 0.158 | 7.018 | 否 | 9/16 |

## 复现与完整性

逐题记录存于 `runs/ca20_heldout/`，`summary.json` 保存冻结队列、权重、分母、时间分布、失败分类和区间。汇总核对每组的完整冻结题单、配对端点、观测元数据、解析曲率来源和 Oracle 的前缀单调性。

从项目根目录运行。CPU 计时在原生四分片、Neural A* 质量和 CUDA 评估结束后单独执行。

```bash
export TMPDIR=/home/sdu/tmp MPLCONFIGDIR=/home/sdu/tmp/matplotlib
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/home/sdu/miniconda3/envs/vim/bin/python
module=simulation.benchmarks.ca20_heldout
"$python" -m "$module.evaluate" uneven_planner
"$python" -m "$module.evaluate" t_hybrid_astar_smooth
"$python" -m "$module.evaluate" neural_astar_spline
"$python" -m "$module.evaluate" cuda
taskset -c 4 "$python" -m "$module.evaluate" cpu
"$python" -m "$module.report" env000039 env000015 env000040 env000077
"$python" -m pytest -q tests/
```
