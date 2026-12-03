# Task 17A · Batch 2A 开发集与 Gazebo 验收

证据范围为开发集小样本诊断和 Task 15A 的三道仿真配对题。

T-Hybrid Smooth 在静态和动态组的 Strict 1.6 都从 0/20 提高到 10/20。Neural A* Spline Fit 分别从 0/20 提高到 8/20 和 7/20，返回路径的端点位姿全部通过。CAP 校准配置完成三题复验，到达率仍为 0/3。

## 共享输入与审计

- 固定 `val` 的 20 个环境，每个环境取一道题。两种模式共用题目和 `mask_seed=20260821`。用固定种子从已有 SE(2) 请求清单抽样。开发集生成清单缺少 `path_0` 的独立请求位姿，因此这批题使用有对应请求记录的路径。[固定题单](tasks.json)
- 两种部分观测共用端点驱动的 UAV 扫描。动态档在可见区域铺设 `corridor_dynamic` 障碍，扫描与投放仅使用起终位姿。五层可见栅格及起终位姿逐方法一致。实际 PCSEG 回波保留在占用层，端点保护用于扫描和投放。
- `Clear` 检查完整物理占用，`Forb` 检查可见配置空间和边界。200 个点加上每条连线的两个内三分点，共 598 个位置。长段再按 auditor 的半格间隔加密。`Stab` 使用完整 3D 航向场最小余量 `> 0`，另列 `> 0.15 m`。`Yaw` 联合检查两端位置 ≤ 0.20 m 和车身航向及切向 ≤ 0.35 rad。`Strict` 联合 Clear、Forb、Stab、Yaw、曲率和有限值。
- B-spline、Uneven 原生多项式与 Path MeanFlow 使用 1,001 个解析曲率样本。Raw 折线的拐点对应切向跳变，表中的 Raw 峰值采用 1,001 个弧长采样点上的差分估算。折线拐点按切向连续性判为曲率超限。1.6 m⁻¹ 是主阈值，2.1 m⁻¹ 是敏感度阈值。
- Uneven 从可见表面生成 0.05 m PCD。通过有无支持点把未知与观测障碍映射到原生不可通行层，内部仍使用原版地形拟合与搜索优化。高程裁剪采用 PCD 自身范围。Setup 为 PCD 生成及写入加 `map_setup_s`，Query 为 `planner_compute_s`。
- T-Hybrid 在未膨胀的可见栅格上应用原生车辆碰撞查表。地形代价使用恢复到世界坐标的法向。Smooth 尝试半径 0.625 m 的 Dubins 末端接驳，再锁定两端拟合。Neural Spline Fit 使用同一 26 控制点参数化，固定四个边界控制点，以可见区域局部转弯初始化，并对未达到曲率门槛的候选执行序列二次规划。两种后处理各复用对应 Raw 的同一次搜索，只取可见障碍 ESDF。每个返回候选均检查 0.20 m 可见障碍净空与 auditor 的地图边界内缩。CLI 记录不可变的前驱状态。静态题 env000042/path_1 的 200,000 步循环回溯修复成 370 个状态，平滑后峰值为 1.46 m⁻¹。
- 离线推理在本机 CPU 上运行。Query 包含后处理，通用 UAV 观测、完整物理审计及模型一次性加载单列在计时范围之外。Len 与 Peak κ 以已找到的路径为分母，时间列使用有对应耗时的任务。墙钟来自本机并行运行期间，Raw 与对应后处理共享一次搜索测量。
- 原始方法见 [Uneven Planner](https://arxiv.org/abs/2309.06115)、[Dolgov 等的解析接驳与平滑](https://journals.sagepub.com/doi/10.1177/0278364909359210)、[Neural A*](https://proceedings.mlr.press/v139/yonetani21a.html) 与 [CAP](https://arxiv.org/abs/2508.08108)。

## 同题离线结果

布尔指标均以 20 题为分母。Strict 给定 Found 单列找到路径后的 Strict 1.6 比例。Gate@16 拒绝计入未放行。逐题记录保存在本机的 `records/` 目录。

### `static_partial`

| 方法 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | Strict 给定 Found | Len m | Peak κ | Query ms | Setup ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Uneven Planner | 15/20 | 15/20 | 15/20 | 13/20 | 10/20 | 15/20 | 0/20 | 2/20 | 0/20 | 1/20 | 0% | 15.59 | 2.29 | 1409.68 | 100070.14 |
| T-Hybrid Raw | 10/20 | 9/20 | 9/20 | 10/20 | 10/20 | 1/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0% | 17.35 | 4217.46 | 10249.79 | 255.96 |
| T-Hybrid Smooth | 10/20 | 10/20 | 10/20 | 10/20 | 10/20 | 10/20 | 10/20 | 10/20 | 10/20 | 10/20 | 100% | 17.69 | 1.55 | 10338.60 | 255.96 |
| Neural A* Raw | 20/20 | 20/20 | 20/20 | 9/20 | 9/20 | 1/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0% | 14.92 | 60.47 | 146.49 | 0.20 |
| Neural A* Spline Fit | 16/20 | 16/20 | 16/20 | 9/20 | 9/20 | 16/20 | 12/20 | 13/20 | 8/20 | 9/20 | 50% | 16.33 | 2.64 | 402.83 | 0.20 |
| Path MeanFlow K=1 | 20/20 | 19/20 | 17/20 | 14/20 | 14/20 | 20/20 | 7/20 | 16/20 | 4/20 | 10/20 | 20% | 16.21 | 1.88 | 64.29 | 2.86 |
| Path MeanFlow Gate@16 | 11/20 | 11/20 | 11/20 | 10/20 | 10/20 | 11/20 | 11/20 | 11/20 | 10/20 | 10/20 | 91% | 15.49 | 1.51 | 201.46 | 3.21 |

- T-Hybrid Smooth 平均后处理 88.8 ms。`curvature_bounded` 10。
- Neural A* Spline Fit 平均后处理 256.3 ms。`curvature_bounded` 12，`rejected` 4，`visible_safe_fit` 4。

### `dynamic_partial`

| 方法 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | Strict 给定 Found | Len m | Peak κ | Query ms | Setup ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Uneven Planner | 15/20 | 15/20 | 15/20 | 13/20 | 10/20 | 15/20 | 1/20 | 2/20 | 0/20 | 1/20 | 0% | 15.50 | 20.57 | 1097.18 | 73106.72 |
| T-Hybrid Raw | 10/20 | 9/20 | 9/20 | 10/20 | 10/20 | 1/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0% | 17.37 | 2424.50 | 9695.00 | 274.38 |
| T-Hybrid Smooth | 10/20 | 10/20 | 10/20 | 10/20 | 9/20 | 10/20 | 10/20 | 10/20 | 10/20 | 10/20 | 100% | 17.48 | 1.57 | 9814.40 | 274.38 |
| Neural A* Raw | 20/20 | 20/20 | 20/20 | 9/20 | 9/20 | 1/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0% | 15.16 | 72.29 | 155.30 | 0.20 |
| Neural A* Spline Fit | 14/20 | 14/20 | 14/20 | 8/20 | 8/20 | 14/20 | 9/20 | 11/20 | 7/20 | 8/20 | 50% | 16.54 | 2.83 | 621.34 | 0.20 |
| Path MeanFlow K=1 | 20/20 | 12/20 | 11/20 | 15/20 | 15/20 | 20/20 | 6/20 | 16/20 | 2/20 | 7/20 | 10% | 16.38 | 1.85 | 66.16 | 3.01 |
| Path MeanFlow Gate@16 | 7/20 | 7/20 | 7/20 | 6/20 | 6/20 | 7/20 | 7/20 | 7/20 | 6/20 | 6/20 | 86% | 15.78 | 1.51 | 202.88 | 3.48 |

- T-Hybrid Smooth 平均后处理 119.4 ms。`curvature_bounded` 10。
- Neural A* Spline Fit 平均后处理 466.0 ms。`curvature_bounded` 9，`rejected` 6，`visible_safe_fit` 5。

Uneven 全图参考额外运行 `env000000/path_1`。Found 为 False，Setup 133988.09 ms，Query 0.07 ms。

## Neural A* 重训

RTX 2060 上从头训练原版 VGG16-BN U-Net 和可微 A*。训练和验证各 100 个环境，训练 10,000 条请求、验证 1,000 条请求。掩码混合概率 0.5，训练逐轮变化而验证固定。使用 Moore 最短路监督、L1 损失、RMSprop、学习率 0.001、batch 4、4 个数据 worker 和官方训练搜索比例 0.25。无法生成可达标签的观测不进入训练或验证损失。

| Epoch | Train loss | Val loss |
| --- | --- | --- |
| 1 | 0.032594 | 0.037335 |
| 2 | 0.033473 | 0.035956 |
| 3 | 0.033147 | 0.035197 |
| 4 | 0.032928 | 0.035885 |
| 5 | 0.032341 | 0.034808 |
| 6 | 0.032493 | 0.035759 |
| 7 | 0.030862 | 0.031482 |
| 8 | 0.028865 | 0.030760 |
| 9 | 0.028175 | 0.030267 |
| 10 | 0.027648 | 0.028521 |
| 11 | 0.027025 | 0.030314 |
| 12 | 0.027199 | 0.029544 |
| 13 | 0.027532 | 0.028751 |

[训练收敛曲线](neural_training_convergence.png)

共执行 32,500 次更新，墙钟 176.4 分钟，PyTorch 峰值显存 2.91 GiB。最低验证 loss 0.028521 出现在第 10 轮。该轮缺少可达标签的训练请求为 56 条，验证请求为 1 条。

权重 `baselines/checkpoints/neural_astar_forest_pcseg.pth`。逐轮记录和完整配置 `baselines/checkpoints/neural_astar_forest_pcseg.pth.json`。

验证 loss 连续三轮的改善均低于 0.0003，达到预设早停条件。

## CAP 三题配对复验

回放采用 Task 15A 的 `fine_costmap` 原始场景数组、Scout、原参考路径、实体障碍和 0.05 m costmap。目标容差保持 0.35 m 与 0.35 rad。Strict V2 记录复用自 Task 15A。原 CAP 三题的实际参数为点足迹、0.10 rad/s、0.30 rad/s² 和禁用间距 −0.10 m。

采用完整跑完三题且原库无异常退出的 1.5 m 间距。角速度和加速度采用 Scout 原生局部规划参数 1.0 rad/s 与 0.6 rad/s²。优化器与 costmap 共用 Scout 多边形足迹，CAP 姿态参数保持 12、9 和 3.2。

| 题 | 配置 | 到达 | 最大倾角 ° | 最大横偏 m | 最小净空 m | 执行 s | 结束状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | CAP before | 否 | 22.77 | 2.02 | — | 60.02 | timeout |
| 0 | CAP 1.0 m | 否 | 38.81 | 9.75 | — | 49.62 | native_sigsegv |
| 0 | CAP 1.5 m | 否 | 39.37 | 12.19 | — | 60.02 | timeout |
| 0 | Strict V2 + Path MeanFlow | 是 | 31.25 | 0.21 | — | 13.16 | controller_succeeded |
| 1 | CAP before | 否 | 40.84 | 10.77 | 1.482 | 60.00 | timeout |
| 1 | CAP 1.0 m | 否 | 23.66 | 4.59 | 0.393 | 60.00 | timeout |
| 1 | CAP 1.5 m | 否 | 22.59 | 4.47 | 0.214 | 60.02 | timeout |
| 1 | Strict V2 + Path MeanFlow | 是 | 21.11 | 0.24 | 0.350 | 11.91 | controller_succeeded |
| 2 | CAP before | 否 | 9.52 | 1.13 | -0.000 | 17.58 | immobile |
| 2 | CAP 1.0 m | 否 | 44.67 | 1.62 | 0.941 | 56.48 | immobile |
| 2 | CAP 1.5 m | 否 | 5.82 | 0.84 | 0.648 | 15.01 | immobile |
| 2 | Strict V2 + Path MeanFlow | 是 | 30.25 | 0.09 | 0.062 | 13.50 | controller_succeeded |

原 CAP 与两档校准均为 0/3，历史 Strict V2 + Path MeanFlow 为 3/3。Task 1 最大横偏从 10.77 m 降至 4.47 m，仍超时。Task 0 的 1.0 m 档在出界附近 SIGSEGV，表中保留退出前的里程计统计。1.5 m 档也跑出 20 m 地图，最大横偏 12.19 m。Task 2 在 1.5 m 档的净空增加，最终停滞。

原库建图调用 `AddEdgesAngle()`，姿态边权由 `weight_viapoint=3.2` 提供。源码中的 `AddEdgesViaPoints()` 调用被注释，已加载二进制的 `buildGraph(double)` 中也无该调用。间距影响 via-point 容器与完成条件，优化器没有对应的横向跟踪边。

CAP 各臂均在 `/proc/PID/maps` 验证原库 `/home/sdu/yrf/devel/lib/libteb_local_planner.so`，并验证 `/subgrid_map` 的入向 TCPROS。两套 costmap 的 lethal cells 与原场景逐格一致。

| 题 | CAP 1.5 m PID | 原库映射段 | TCPROS | 全局 / 局部 lethal cells |
| --- | --- | --- | --- | --- |
| 0 | 51666 | 6 | True | 0 / 0 |
| 1 | 53349 | 6 | True | 392 / 392 |
| 2 | 50942 | 6 | True | 641 / 641 |

[轨迹对照](cap_calibration_overview.png) · [姿态对照](cap_calibration_attitude.png) · [逐臂证据](cap_evidence.json)

## 核验与运行状态

- Pytest `170 passed, 1 deselected, 1 warning, 25 subtests passed in 22.05s`。按零读取红线排除了直接读取独立集的完整性测试，配置分离测试保留。
- 黄金推理最大误差 `0.0`。
- pytest 文件打开跟踪中独立测试集路径的命中数 `0`。
- 两份部分观测逐题复核拥有相同的视域、高程、法向和请求位姿。动态数据构造的文件打开跟踪中，专家轨迹文件命中为 0。
- Studio `127.0.0.1:8788/api/health` 返回 `ok`。训练过程保留 Studio 服务。
- 当前导航进程与僵尸计数 `0` 与 `0`。CAP 两次回放均释放独立仿真端口。

```text
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p3   30G   28G  1.6G  95% /
/dev/nvme0n1p4  416G  333G   62G  85% /home
```
