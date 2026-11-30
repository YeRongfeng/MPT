# 基线复现进度

这份记录用普通语言说明：我们在比什么、已经做完什么、卡在哪里。
技术命令可以回到对应的方法说明页。

当前完整的比较清单和主表/supplementary/diagnostic 分层见
[`BASELINE_MATRIX.md`](BASELINE_MATRIX.md)。

## 我们在做什么

论文要回答的不是“谁在所有指标上都最好”，而是：

> 在崎岖地形上，一次前向生成的全局路径，相对在线搜索/优化，可行性差多少、时间省多少。

所以外部方法必须接到**同一套硬指标**上：规划区域、倾覆稳定性、曲率、起终点朝向。找不到路或超时，一律记为不可行。

当前确定要准备接入的外部 baseline 包括：

1. Uneven Planner（privileged full observation / partial point-cloud observation）
2. Neural A*
3. Kicki neural B-spline
4. MPD

此外，Uneven Planner 需要以**原版 ROS 规划链路**单独复现；当前数据生成时
使用的是加入了新的 occupancy/连续稳定性判据的修改版，不能直接当成原版
baseline。

仓库里此前准备过的 T-Hybrid terrain-aware 对照可以作为额外搜索行；TRG
已从 `baselines/` 清除，不替代上面的生成式/学习式 baseline 计划。

当前本地实现/材料的状态是：

1. T-Hybrid A*（已接 ROS smoke）
2. Uneven Planner（旧 800-task 结果因空地图缓存作废；partial point-cloud validation 正在运行）
3. Neural A*（20-epoch 训练和冻结 60 环境/800 任务 validation 评估已完成）
4. Kicki（官方 `bspline` 源码已固定；MPT 输入适配和 checkpoint 待定）
5. MPD（官方源码已固定；IsaacGym/模型目录和 MPT 适配待定）

Path MeanFlow 当前 canonical Stage 1 权重为
`data/path_meanflow_uav_canonical_mgda_sgd/stage1_best.pth`。此前完成 800-task
validation 的 `data/stage1_uav_mask_retrained/stage1_best.pth` 是旧物理帧参考，不能与
当前 canonical Stage 2 相减作为阶段增益；`data/path_meanflow/` 下的 Stage 1 / Stage 2
来自更早的椭圆 mask 协议，只保留作 legacy diagnostic。

---

## 2026-08-17 第一步：统一评价接口

没有统一接口，各方法各报各的数字，后面没法写论文。

所以先做了 `baselines/common.py`：读同一套 val 任务、同一套 mask、同一套 `trajectory_validity_metrics`。

约定：

- 部分观测时，mask=0 的格子（没看到或不能走）对搜索器就是障碍。
- 完整地形只给 Uneven 这类 privileged 方法，以及离线打分。
- 输出都变成二维路径，再用同一套硬检查。

---

## 2026-08-17 至 2026-08-20：保留的 terrain-aware 对照

当前保留的搜索对照是官方 T-Hybrid ROS 节点。Uneven Planner 按上游 ROS 链路
在 `baselines/` 内接入，使用完整高程并
标记 privileged。

---

## 2026-08-17 第四步：Path MeanFlow 接到同一张表

Stage 1、Stage 2 的权重都能被 `load_model` 读进来，表示版本和当前代码一致。

在 val/env000000 的 path_0 上各跑了一次（一次前向，一个 source）：

- 都能出路径，规划区域和端点朝向通过
- 倾覆、曲率未通过
- Stage 1 约 1.3 s（含加载），Stage 2 约 0.7 s

这只是一条任务，不能当成第二阶段失败或成功的结论。它只证明：自己的方法和别人已经走同一套打分。

要用 conda 环境 `vim`，并且加上  
`LD_LIBRARY_PATH=$CONDA_PREFIX/lib`，否则 Pillow 会报 GLIBCXX 错误。项目里的 `.venv` 缺 `timm`，跑不了 Path MeanFlow。

说明页：[path_meanflow.md](path_meanflow.md)

---

## 2026-08-20 搜索基线改成 T-Hybrid A*

已选定 Liu et al., IROS 2023 的 T-Hybrid A*：官方搜索代码 + 我们的 20 m / κ=2.1 地图车辆数字。占据来自 mask，俯仰/滚转/粗糙度来自高程和法向，评分仍用余量 > 0。

复现必须走官方 ROS 节点，不能剥 ROS。剥掉以后 smoother、tf、官方 `planner.cpp` 都不在回路里，和 Uneven 也无法在同一 ROS 环境下比。

评价入口仍是 `--method t_hybrid`，但改为 `roslaunch Thybrid_astar path_plan_eval.launch`，发 `/map`、`/initialpose`、`/move_base_simple/goal`，收 `/sPath`。地形文件用 ROS 参数 `terrain_data_path`，不再写死 `/home/nubot/...`。

无 ROS 的 CLI 只当诊断，主表不用。catkin 包已编在 `baselines/t_hybrid_ws`。ROS smoke（val/env000000 path_0，部分观测）：找到路，约 14 s；规划区域和倾覆通过；曲率和朝向不过。官方 smoother 让最大曲率从剥 ROS 时的几百降到约 5.5，路径已经不是同一条。

说明页：[hybrid_astar.md](hybrid_astar.md)。

后续和 Uneven 的公平对比也放在 ROS（或 ROS 仿真）里做，而不是各写一个脱 ROS 的命令行。

## 2026-08-21：Uneven Planner ROS smoke

在 `baselines/third_party/uneven_planner_original` 内复制了上游的
`UnevenMap + KinoAstar + ALMTrajOpt` 源码，并增加一次性 ROS 入口；外部
`/home/sdu/reference_project/...` 保持只读。高程网格先转为 PCD，空 map 文件
让原版按自己的构图代码重新计算地形表示。

`val/env000000/path_0` 的 smoke：前端 200 点，ALM 外层 8 次收敛，规划时间
约 2.96 s；找到路径，规划区域、曲率、终点 yaw 通过，统一稳定性检查未通过。
这只是单任务诊断，不能代表全量 val 结果。

---

## 现在还卡住的

T-Hybrid 已在 ROS 下 smoke 一条，全量 val 还没跑。  
Uneven Planner 已完成一条 ROS smoke。Neural A* 官方源码已固定到
`baselines/third_party/neural-astar`，MPT 栅格转换层、官方模型加载和统一评估入口
已经完成。在线训练和共享评估均使用物理坐标的新 UAV mask；训练 seed 按
`base_mask_seed + epoch + sample_id` 变化，验证固定。官方 VGG-UNet 的 100x100
输入采用不可通行的右/下 padding 到 112x112，输出再裁回原尺寸。物理坐标 GPU
预检已经通过；在该记录时正式训练只有中间 best/last checkpoint，尚不能报告最终
baseline。随机权重和预检权重不会被计为 baseline。Kicki 官方
`bspline` 分支也已固定到 `baselines/third_party/kicki-neural-path-planning`
（`fc61a01`），其预训练模型和 256x128 车辆局部规划输入仍未适配 MPT。MPD 官方
`mpd-splines-public` 也已固定到 `baselines/third_party/mpd-splines-public`
（`3676cbf`），但它的原生推理依赖 IsaacGym、机器人环境和外部模型目录，尚未
改写成 MPT 适配器。

随后完成 batch 2/4/8 的各 10-update 吞吐预检，batch 8 在已测范围内最佳，
约 0.1657 s/update、0.0207 s/sample，峰值分配显存约 1.05 GiB。起点原点方案会使
冻结训练集 27,445/32,000、验证集 683/800 条轨迹越出起点原点方案的
`[-10,10]^2`，因此没有采用该原点。2026-08-27 最终保留起终点中点原点，并将
模型侧 canonical 栅格独立扩为 24 m、120 x 120，保持 0.2 m 分辨率。旋转 padding
只作为 `support_valid`，不再当作障碍做 footprint 腐蚀；物理 stability/cost
仍保持 20 m、100 x 100。冻结训练 32,000/32,000、验证 800/800 条全部保留，
启动时写入 `canonical_sample_policy.json`，不再生成样本过滤清单。
真实 batch-8 Stage 1 MeanFlow loss/JVP 反向 GPU 预检通过，峰值 allocated/reserved
显存约 1.01/1.41 GiB，不需要因 canonical 画布扩展降低 batch size。

同日获批的 Path MeanFlow 正式链路曾由
`mpt-path-meanflow-uav-canonical-mgda-sgd.service` 启动：先运行 20-epoch UAV-mask
Stage 1，再从本次最佳 Stage 1 自动进入 50,000-update 的 MGDA + plain SGD
Stage 2。该次运行使用了错误的固定过滤，现已停止且没有有效 checkpoint。修正后的
训练于 2026-08-27 16:46 CST 用同一服务名重新启动，但在 epoch 0 后因表示诊断混用
canonical/physical 航向而退出，且没有 checkpoint。诊断已修正并通过真实冻结验证
batch；同一服务于 18:16 CST 从头恢复。输出仍只允许位于
`data/path_meanflow_uav_canonical_mgda_sgd/`；旧 validation 数字继续明确标为旧
checkpoint 的结果；在该运行完成前不更新指标。epoch 3 完成后按批准中断并消除
`num_workers=0` 的单进程输入瓶颈：共享 epoch 状态使 4 个 persistent workers 保持
`base_mask_seed + epoch`，真实 mask 精确检查通过；2/4-worker 预检为 `2.19/2.99`
updates/s。同一服务于 22:26 CST 从 epoch 3 checkpoint 恢复。

2026-08-25 已确认 Neural A* 不继承上述 canonical 表示，改在物理地图坐标训练。
新在线数据集严格使用冻结 `240/60` 环境划分、`32,000/800` context 和新 UAV mask，
无路径回退；共享 baseline 评估也切换到同一 UAV mask。Moore 标签准备经等价向量化后
约为 0.026 s/sample。物理坐标 batch-8/50-update GPU 预检无越界、断连、NaN 或 OOM，
平均 0.1578 s/update，峰值显存约 1.03 GiB。正式循环已支持 resume、逐 epoch 固定验证
以及仅 best/last 两个 checkpoint。20-epoch 正式训练已于 2026-08-25 获批并以
`mpt-neural-astar.service` 启动；该时点完整 20-epoch 训练尚未结束，不能报告 baseline 结果。
固定日志为 `baselines/checkpoints/neural_astar_training.log`。

2026-08-26，batch 8 已完成 epoch 0--9，epoch 8 的验证 loss `0.020008` 为当时最佳。
epoch 10 的 `forest_env000090/path_58` 在新 mask 下需要约 2549 次可微 A* 展开，导致
batch 8 在 6 GB RTX 2060 上重复 OOM。经确认后从 epoch 9 的 last checkpoint 改用
batch 4 恢复；mask、`Tmax=0.25`、学习率和其余数据协议不变。该批量切换必须随最终
checkpoint 一同披露，不能把训练描述成全程 batch 8。

20 epochs 已于 2026-08-26 正常完成。总更新数为 120,000；best checkpoint 来自
epoch 13，固定验证 loss 为 `0.019640`，last checkpoint 为 epoch 19。随后在
`dataset1/val/env000000/path_0` 上完成共享评估 smoke：Neural A* 找到路径，78 次
展开、约 2.79 s，规划区域通过；稳定性、曲率和端点 yaw 未通过，故 strict=false。
这是一条接口诊断，不是全量 baseline 结果。

随后按 checkpoint 内冻结的 validation 清单完成 60 环境/800 任务评估，环境与任务均
无遗漏或重复。desert/forest 缺失的 40 张 stability map 使用已有预计算实现生成到
`baselines/evaluation_assets/stability_maps/`，没有写入外部 uneven_planner 数据集。
全量结果：Found `100%`、规划区域通过 `100%`、稳定性通过 `79.5%`、曲率通过
`1.625%`、端点 yaw 通过 `1.5%`、Feasible@1 `0%`；平均规划时间 `0.0474 s`，
p95 `0.0576 s`。这是 validation 结果，不是受保护的最终测试结果。

## 2026-08-26：当前 Path MeanFlow Stage 1 全量验证

先核对 checkpoint provenance：`data/path_meanflow/stage1_best.pth` 使用旧椭圆 mask，
不能代表重训后的当前方法。最终选用文档指定的
`data/stage1_uav_mask_retrained/stage1_best.pth`，并复用 Neural A* checkpoint 内完全相同的
60 个 validation 环境、800 个任务以及固定 UAV partial mask。任务键无遗漏或重复。

当前 Stage 1 的全量结果为：Found `100%`、规划区域通过 `84.375%`、稳定性通过
`82.625%`、曲率通过 `37.5%`、端点 yaw 通过 `100%`、Feasible@1 `27.5%`；平均规划
时间 `0.0115 s`，p95 `0.0118 s`。分域 Feasible@1 为 dataset1 `28.75%`、desert
`28.64%`、forest `23.33%`。

相对 Neural A*，Feasible@1 配对提升 `27.5` 个百分点；以环境为重采样单位的
10,000 次 bootstrap 95% CI 为 `[24.0, 31.0]` 个百分点。800 个任务中有 220 个
Neural A* 不可行而当前 Stage 1 可行。结果仍属于 validation，不是受保护的最终测试。

旧 `data/path_meanflow/stage2_best.pth` 以旧椭圆 mask Stage 1 为源，且未通过 Stage 2
准入协议；因此不能和当前 Stage 1 拼成阶段提升结论，也不进入当前主方法对比。

## 2026-08-28：当前 Path MeanFlow Stage 1 完成及 Stage 2 mask 修正

当前 canonical+UAV Stage 1 已完成 20 epochs/80,000 updates；best 为 epoch 18，
validation loss `0.1250840`。随后自动启动的 Stage 2 在 update 3373 因端点落入 mask=0
退出。审计确认 Stage 2 构造 train/validation 数据集时遗漏传递 `--mask_source uav`，
因此该段实际使用 legacy mask，不能作为当前方案结果。

Stage 2 现已显式使用 CLI 冻结的 UAV mask source，并在允许局部障碍遮挡旧轨迹中段的
同时，保护起终点和 0.5 m endpoint-yaw 通道经过车辆半径腐蚀后仍有效；新语义为
`uav_observation_local_obstacles_endpoint_yaw_protected_v6`。128-seed 单元回归、原异常
样本和 2-update MGDA+SGD GPU 预检通过。正式 Stage 2 从当前 `stage1_best.pth`
重新开始；作废运行的 update-3300 `stage2_best.pth` 不续接、不报告为候选结果。
修正后的 50,000-update 正式 Stage 2 已于 16:17 CST 在原输出目录启动；update 300
时服务 active 且主进程占用约 2.7 GiB GPU。此处只记录运行健康状态，早期指标不作为
完成结果。

## 2026-08-28：当前 Stage 2 与 Neural A* 冻结验证对比

修正后的 MGDA+plain-SGD Stage 2 已完成 50,000 updates。所选 checkpoint 的内部
固定 validation 为 `Safe@1=46.667%`、`strict-valid=44.583%`，四项 paired
regression 均不超过 5% 上限。baseline 推理适配器已补齐训练一致的 120 x 120
canonical 输入、法向旋转和输出到物理坐标的反变换。

随后用同一 `mask_seed=20260817`、同一冻结 60 环境和完全相同的 800 个任务键重跑
Stage 2 与 Neural A*。Stage 2 的 Feasible@1 为 `54.375%`，Neural A* 为 `0%`；
环境 bootstrap 的配对增量 95% CI 为 `[+50.49, +58.45]` 个百分点。Stage 2 分域
Feasible@1 为 dataset1 `51.0%`、desert `61.82%`、forest `52.78%`。完整协议、
逐项指标和 source 文件见
`evaluation_results/current_stage2_neural_astar_frozen_validation_comparison.json`。

该结果标记为 `validation_diagnostic_not_admitted`，不访问 final test，也不自动改变
论文 Method 准入状态。Neural A* 的 `0%` 不能解释为没找到路径：其 Found 和规划区域
通过均为 `100%`，主要失败来自曲率通过 `1.625%` 和端点 yaw 通过 `1.5%`。

## 2026-08-29：Uneven Planner 旧冻结 validation（已作废）

Uneven Planner 使用 vendored ROS `KinoAstar + ALMTrajOpt` 链路，在 Neural A*
checkpoint 冻结的同一组 60 个环境、800 个唯一任务上完成评估。输入为完整高程 PCD，
因此该行明确标记为 privileged；任务键、stability map 和统一 hard checker 与部分观测
方法一致。800 条均找到路径，无 timeout、no-path 或 ROS exit。

全量结果：Found `100%`、规划区域通过 `100%`、稳定性通过 `80.0%`、曲率通过
`48.875%`、端点 yaw 通过 `100%`、Feasible@1 `40.0%`；平均规划时间 `2.6291 s`，
p95 `3.1887 s`。分域 Feasible@1 为 dataset1 `40.75%`、desert `46.82%`、forest
`30.0%`。

PMTA checkpoint 与 Uneven Planner 在相同任务键上的 Feasible@1 差值曾记录为 `+14.375`
个百分点，环境 bootstrap 95% CI 为 `[+9.76,+19.00]`。这只能解释为同任务上的描述性
差异，不能解释为同信息条件排名：Uneven Planner 使用完整地形，本文方法使用部分
观测。原始结果和配对审计分别为
`evaluation_results/uneven_current_frozen_validation.json` 与
`evaluation_results/current_stage2_external_baselines_frozen_validation_comparison.json`。
证据标签为 `validation_privileged_baseline`，未访问 final test。

上述结果随后因输入链路审计作废：适配器创建的零字节 `.map` 被上游误当成有效缓存，
因此 PCD 没有参与 `SE(2)` 地形构图，规划实际使用默认平坦 map buffer。修正后的
Uneven Planner 先将 `0.2 m` 高程连续采样成 `0.05 m` PCD，并分别记录纯规划时间、
地图预处理时间和端到端时间。partial point-cloud 单任务 smoke 已严格可行，纯规划
`0.293 s`、地图预处理 `51.33 s`、端到端 `53.43 s`；冻结 800-task validation 已按
8 个确定性 shard 启动。旧 `40.0%` 和 `2.6291 s` 不得再引用。
