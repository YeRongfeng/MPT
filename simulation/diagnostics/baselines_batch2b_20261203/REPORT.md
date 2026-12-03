# Task 17B · 同底座神经基线开发集验证

使用 [Task 17A 固定题单](../baselines_batch2a_20261203/tasks.json) 的 20 道 `val` 题。
静态和动态各评估一次，`mask_seed=20260821`，`p_mask=1`。
三个基线共用主线的地形 CNN、走廊分支、6 层 DiT 和 26 控制点边界锁定三次 B-Spline。
模型状态为 44 维白化自由控制点。训练数据为森林开发集的 10,000 条示范和 1,000 个验证请求。

## 训练收敛

Stage 1 使用相同的示范准入、UAV 掩码混合（0.5）、`safe_off_route` 和 AdamW（学习率 0.0001，batch 8）。
三个模型从随机权重开始训练。复用了主线对相同训练示范的目标样条拟合缓存，三组均按当前掩码重新做准入。
确定性模型使用白化坐标 MSE、走廊损失 0.1 和端点预测曲率辅助 0.05。
CFM 使用均匀时间、线性 OT 条件路径和速度 MSE，DDPM 使用 1,000 步 cosine 表与噪声 MSE。两者的走廊损失权重均为 0.1。
Stage 1 默认导出第 20 轮。验证避障通过率以固定的 1,000 个端点请求为分母，CFM 和 DDPM 使用 20 步采样，DDPM 在训练期的验证中关闭引导。

| 模型 | 已完成 epoch | 更新数 | 接纳 / 尝试（末轮） | 初轮 / 末轮训练 loss | 有观测通路且路径可通行（最近验证） | 训练墙钟 |
| --- | --- | --- | --- | --- | --- | --- |
| det_spline_reg | 20 | 25000 | 8893/10000 | 0.44653 / 0.22918 | 542/1000 | 38.6 min |
| cfm_ode | 20 | 25000 | 8893/10000 | 0.85731 / 0.40218 | 523/1000 | 35.6 min |
| spline_ddim_guidance | 20 | 25000 | 8893/10000 | 0.52831 / 0.26841 | 471/1000 | 35.5 min |

确定性 Stage 2 使用单轨迹、特权稳定场、单位归一化 MGDA 和 SGD（学习率 0.001，batch 4，梯度裁剪 1.0）。初始状态及每 500 步在固定 100 题上验证，按主线的 5% 配对回归上限筛选最佳快照。20 题对比预先固定为 u10000，最佳准入快照另存。

| 快照 | Update | Val cost | Safe@1 | 通过配对回归筛选 |
| --- | --- | --- | --- | --- |
| 初始 | 0 | 9.57 | 13% | 是 |
| 最佳准入 | 0 | 9.57 | 13% | 是 |
| 最近 | 10000 | 8.77 | 21% | 否 |

第 10,000 步时，初始 Safe@1 合格题中有 6/13 退步，新增 14 道合格题。 [逐 500 步验证](../../../runs/baselines_2b/det_spline_reg_stage2/validation.jsonl)

## DDIM 可见梯度引导

DDIM 从 951 到 1 做 20 步确定性更新。每步对预测的干净白化状态反传。代价来自车辆中心可见可通行栅格的有符号距离、可见法向估算的纵向和横向支撑风险及解析曲率超限（1.6 m⁻¹）。梯度范数超过 1 时按单位范数缩放。统计的是每条轨迹在白化坐标中的引导步长。

在与 20 题环境互斥的 6 道验证题上，跨双观测各测一次，最终选择 η=0.3。保留所有有效端点请求均返回有限路径的正步长，依次按 Strict 1.6、Curv 1.6、Forb、平均峰值曲率和较小步长选择。η=0 作为同源参考。 [步长扫描与题单](guidance_selection.json)

| η | Found | Forb | Curv 1.6 | Strict 1.6 | Peak κ |
| --- | --- | --- | --- | --- | --- |
| 0 | 12/12 | 9/12 | 0/12 | 0/12 | 4.16 |
| 0.01 | 12/12 | 9/12 | 0/12 | 0/12 | 3.49 |
| 0.03 | 12/12 | 9/12 | 0/12 | 0/12 | 2.74 |
| 0.1 | 12/12 | 9/12 | 1/12 | 0/12 | 2.19 |
| 0.3 | 12/12 | 9/12 | 1/12 | 1/12 | 2.50 |

## 20 题对比及延迟

所有通过数以 20 题为分母。放行精度为 Strict 通过数除以 Found 数。Len 与 Peak κ 以返回路径为分母。曲率审计使用与 Batch 2A 相同的 1,001 个解析样本。Gate@16 复用同一个 598 点 Visible Gate，所有拒绝计入全分母。CFM 与 DDIM 的地形 CNN 与走廊编码在一个查询中只算一次，带时间的引导 token 每步计算一次并广播给所有候选。

新基线在旋转时只插值可见法向。K=1 和 Gate@16 的首个源在 CPU/GPU 间固定配对。Path MeanFlow 参考沿用 Batch 2A 的适配器，包括它的 K=1 栅格插值和设备端随机数规则。方法间的结果以同题同观测模式为配对单位。

CPU 为 i7-1165G7，Torch 使用 1 个计算线程。GPU 为 RTX 2060，计时计入设备同步。Setup 包括规划输入准备及 DDIM 可见距离场。Query 包括模型前向、多步积分或去噪、DDIM 可见梯度、解码和筛选。通用观测生成、一次性权重加载和完整地形评分在两列之外。

### `static_partial` · CPU

| 方法 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | 放行精度 1.6/2.1 | Len m | Peak κ | Query ms | Setup ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Det spline S1](records/cpu_static_partial_00_det_spline_reg.json) | 20/20 | 20/20 | 19/20 | 16/20 | 12/20 | 20/20 | 5/20 | 11/20 | 3/20 | 9/20 | 15% / 45% | 15.91 | 2.69 | 66.19 | 3.29 |
| [Det spline S2 u10000](records/cpu_static_partial_01_det_spline_reg.json) | 20/20 | 20/20 | 18/20 | 17/20 | 16/20 | 20/20 | 7/20 | 16/20 | 6/20 | 13/20 | 30% / 65% | 16.21 | 2.20 | 64.23 | 3.12 |
| [CFM Euler NFE=1 K=1](records/cpu_static_partial_02_cfm_ode_nfe1.json) | 20/20 | 20/20 | 19/20 | 13/20 | 11/20 | 20/20 | 1/20 | 2/20 | 0/20 | 0/20 | 0% / 0% | 15.84 | 10.49 | 63.23 | 3.13 |
| [CFM Euler NFE=1 Gate@16](records/cpu_static_partial_03_cfm_ode_nfe1.json) | 2/20 | 2/20 | 2/20 | 2/20 | 1/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 100% / 100% | 16.35 | 1.57 | 189.76 | 3.19 |
| [CFM Euler NFE=20 K=1](records/cpu_static_partial_04_cfm_ode_nfe20.json) | 20/20 | 20/20 | 18/20 | 16/20 | 14/20 | 20/20 | 0/20 | 6/20 | 0/20 | 3/20 | 0% / 15% | 15.89 | 4.40 | 586.17 | 3.12 |
| [CFM Euler NFE=20 Gate@16](records/cpu_static_partial_05_cfm_ode_nfe20.json) | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 100% / 100% | 17.62 | 1.45 | 3179.44 | 3.27 |
| [DDIM NFE=20 K=1](records/cpu_static_partial_06_spline_ddim_guidance.json) | 20/20 | 19/20 | 18/20 | 15/20 | 14/20 | 20/20 | 2/20 | 9/20 | 1/20 | 7/20 | 5% / 35% | 15.97 | 2.12 | 669.15 | 4.64 |
| [DDIM NFE=20 Gate@16](records/cpu_static_partial_07_spline_ddim_guidance.json) | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 100% / 100% | 15.45 | 1.49 | 3209.66 | 4.60 |
| [Path MeanFlow K=1](records/cpu_static_partial_08_path_meanflow_stage2.json) | 20/20 | 19/20 | 17/20 | 14/20 | 14/20 | 20/20 | 7/20 | 16/20 | 4/20 | 10/20 | 20% / 50% | 16.21 | 1.88 | 61.45 | 2.77 |
| [Path MeanFlow Gate@16](records/cpu_static_partial_09_path_meanflow_gate16.json) | 11/20 | 11/20 | 11/20 | 10/20 | 10/20 | 11/20 | 11/20 | 11/20 | 10/20 | 10/20 | 91% / 91% | 15.49 | 1.51 | 185.13 | 2.96 |

### `dynamic_partial` · CPU

| 方法 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | 放行精度 1.6/2.1 | Len m | Peak κ | Query ms | Setup ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Det spline S1](records/cpu_dynamic_partial_00_det_spline_reg.json) | 20/20 | 14/20 | 14/20 | 17/20 | 13/20 | 20/20 | 7/20 | 12/20 | 4/20 | 7/20 | 20% / 35% | 16.16 | 3.91 | 62.94 | 3.22 |
| [Det spline S2 u10000](records/cpu_dynamic_partial_01_det_spline_reg.json) | 20/20 | 13/20 | 11/20 | 18/20 | 16/20 | 20/20 | 9/20 | 16/20 | 6/20 | 9/20 | 30% / 45% | 16.49 | 3.11 | 62.66 | 3.20 |
| [CFM Euler NFE=1 K=1](records/cpu_dynamic_partial_02_cfm_ode_nfe1.json) | 20/20 | 12/20 | 12/20 | 15/20 | 14/20 | 20/20 | 1/20 | 3/20 | 0/20 | 1/20 | 0% / 5% | 16.19 | 14.40 | 62.99 | 3.22 |
| [CFM Euler NFE=1 Gate@16](records/cpu_dynamic_partial_03_cfm_ode_nfe1.json) | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 100% / 100% | 16.23 | 1.58 | 188.23 | 3.20 |
| [CFM Euler NFE=20 K=1](records/cpu_dynamic_partial_04_cfm_ode_nfe20.json) | 20/20 | 12/20 | 12/20 | 18/20 | 15/20 | 20/20 | 0/20 | 6/20 | 0/20 | 4/20 | 0% / 20% | 16.30 | 4.70 | 590.92 | 3.21 |
| [CFM Euler NFE=20 Gate@16](records/cpu_dynamic_partial_05_cfm_ode_nfe20.json) | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 100% / 100% | 17.82 | 1.42 | 3080.32 | 3.20 |
| [DDIM NFE=20 K=1](records/cpu_dynamic_partial_06_spline_ddim_guidance.json) | 20/20 | 15/20 | 14/20 | 16/20 | 14/20 | 20/20 | 3/20 | 9/20 | 2/20 | 7/20 | 10% / 35% | 16.24 | 2.38 | 663.33 | 4.52 |
| [DDIM NFE=20 Gate@16](records/cpu_dynamic_partial_07_spline_ddim_guidance.json) | 8/20 | 8/20 | 8/20 | 8/20 | 7/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 100% / 100% | 16.51 | 1.51 | 3235.12 | 4.59 |
| [Path MeanFlow K=1](records/cpu_dynamic_partial_08_path_meanflow_stage2.json) | 20/20 | 12/20 | 11/20 | 15/20 | 15/20 | 20/20 | 6/20 | 16/20 | 2/20 | 7/20 | 10% / 35% | 16.38 | 1.85 | 63.54 | 2.79 |
| [Path MeanFlow Gate@16](records/cpu_dynamic_partial_09_path_meanflow_gate16.json) | 7/20 | 7/20 | 7/20 | 6/20 | 6/20 | 7/20 | 7/20 | 7/20 | 6/20 | 6/20 | 86% / 86% | 15.78 | 1.51 | 191.92 | 3.19 |

### `static_partial` · CUDA

| 方法 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | 放行精度 1.6/2.1 | Len m | Peak κ | Query ms | Setup ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Det spline S1](records/cuda_static_partial_00_det_spline_reg.json) | 20/20 | 20/20 | 19/20 | 16/20 | 12/20 | 20/20 | 5/20 | 11/20 | 3/20 | 9/20 | 15% / 45% | 15.91 | 2.69 | 14.07 | 4.74 |
| [Det spline S2 u10000](records/cuda_static_partial_01_det_spline_reg.json) | 20/20 | 20/20 | 18/20 | 17/20 | 16/20 | 20/20 | 7/20 | 16/20 | 6/20 | 13/20 | 30% / 65% | 16.21 | 2.20 | 9.42 | 3.58 |
| [CFM Euler NFE=1 K=1](records/cuda_static_partial_02_cfm_ode_nfe1.json) | 20/20 | 20/20 | 19/20 | 13/20 | 11/20 | 20/20 | 1/20 | 2/20 | 0/20 | 0/20 | 0% / 0% | 15.84 | 10.48 | 8.98 | 3.59 |
| [CFM Euler NFE=1 Gate@16](records/cuda_static_partial_03_cfm_ode_nfe1.json) | 2/20 | 2/20 | 2/20 | 2/20 | 1/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 100% / 100% | 16.35 | 1.57 | 12.78 | 3.49 |
| [CFM Euler NFE=20 K=1](records/cuda_static_partial_04_cfm_ode_nfe20.json) | 20/20 | 20/20 | 18/20 | 16/20 | 14/20 | 20/20 | 0/20 | 6/20 | 0/20 | 3/20 | 0% / 15% | 15.89 | 4.40 | 85.40 | 3.52 |
| [CFM Euler NFE=20 Gate@16](records/cuda_static_partial_05_cfm_ode_nfe20.json) | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 100% / 100% | 17.62 | 1.45 | 131.80 | 3.49 |
| [DDIM NFE=20 K=1](records/cuda_static_partial_06_spline_ddim_guidance.json) | 20/20 | 19/20 | 18/20 | 15/20 | 14/20 | 20/20 | 2/20 | 9/20 | 1/20 | 7/20 | 5% / 35% | 15.97 | 2.12 | 193.22 | 4.93 |
| [DDIM NFE=20 Gate@16](records/cuda_static_partial_07_spline_ddim_guidance.json) | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 100% / 100% | 15.45 | 1.49 | 242.31 | 4.91 |
| [Path MeanFlow K=1](records/cuda_static_partial_08_path_meanflow_stage2.json) | 20/20 | 19/20 | 17/20 | 18/20 | 15/20 | 20/20 | 6/20 | 18/20 | 4/20 | 14/20 | 20% / 70% | 16.12 | 1.78 | 8.18 | 3.19 |
| [Path MeanFlow Gate@16](records/cuda_static_partial_09_path_meanflow_gate16.json) | 11/20 | 11/20 | 11/20 | 10/20 | 10/20 | 11/20 | 11/20 | 11/20 | 10/20 | 10/20 | 91% / 91% | 15.49 | 1.51 | 11.69 | 3.26 |

### `dynamic_partial` · CUDA

| 方法 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | 放行精度 1.6/2.1 | Len m | Peak κ | Query ms | Setup ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Det spline S1](records/cuda_dynamic_partial_00_det_spline_reg.json) | 20/20 | 14/20 | 14/20 | 17/20 | 13/20 | 20/20 | 7/20 | 12/20 | 4/20 | 7/20 | 20% / 35% | 16.16 | 3.91 | 9.33 | 3.67 |
| [Det spline S2 u10000](records/cuda_dynamic_partial_01_det_spline_reg.json) | 20/20 | 13/20 | 11/20 | 18/20 | 16/20 | 20/20 | 9/20 | 16/20 | 6/20 | 9/20 | 30% / 45% | 16.49 | 3.11 | 9.57 | 3.70 |
| [CFM Euler NFE=1 K=1](records/cuda_dynamic_partial_02_cfm_ode_nfe1.json) | 20/20 | 12/20 | 12/20 | 15/20 | 14/20 | 20/20 | 1/20 | 3/20 | 0/20 | 1/20 | 0% / 5% | 16.19 | 14.39 | 9.23 | 3.71 |
| [CFM Euler NFE=1 Gate@16](records/cuda_dynamic_partial_03_cfm_ode_nfe1.json) | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 1/20 | 100% / 100% | 16.23 | 1.58 | 11.93 | 3.57 |
| [CFM Euler NFE=20 K=1](records/cuda_dynamic_partial_04_cfm_ode_nfe20.json) | 20/20 | 12/20 | 12/20 | 18/20 | 15/20 | 20/20 | 0/20 | 6/20 | 0/20 | 4/20 | 0% / 20% | 16.30 | 4.70 | 87.17 | 3.64 |
| [CFM Euler NFE=20 Gate@16](records/cuda_dynamic_partial_05_cfm_ode_nfe20.json) | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 2/20 | 100% / 100% | 17.82 | 1.42 | 132.31 | 3.71 |
| [DDIM NFE=20 K=1](records/cuda_dynamic_partial_06_spline_ddim_guidance.json) | 20/20 | 15/20 | 14/20 | 16/20 | 14/20 | 20/20 | 3/20 | 9/20 | 2/20 | 7/20 | 10% / 35% | 16.24 | 2.38 | 195.36 | 5.16 |
| [DDIM NFE=20 Gate@16](records/cuda_dynamic_partial_07_spline_ddim_guidance.json) | 8/20 | 8/20 | 8/20 | 8/20 | 7/20 | 8/20 | 8/20 | 8/20 | 8/20 | 8/20 | 100% / 100% | 16.51 | 1.51 | 244.21 | 5.07 |
| [Path MeanFlow K=1](records/cuda_dynamic_partial_08_path_meanflow_stage2.json) | 20/20 | 12/20 | 11/20 | 16/20 | 16/20 | 20/20 | 5/20 | 16/20 | 1/20 | 8/20 | 5% / 40% | 16.39 | 1.85 | 8.28 | 3.32 |
| [Path MeanFlow Gate@16](records/cuda_dynamic_partial_09_path_meanflow_gate16.json) | 7/20 | 7/20 | 7/20 | 6/20 | 6/20 | 7/20 | 7/20 | 7/20 | 6/20 | 6/20 | 86% / 86% | 15.78 | 1.51 | 11.80 | 3.34 |

## 验收

- pytest 共得到 `180 passed, 1 deselected, 1 warning, 25 subtests passed in 21.78s`。按独立集零读取要求排除读取该数据的完整性测试。
- Studio 重启后，`8788/api/health` 返回 `ok`。
- 结果范围为开发集小样本验证。
