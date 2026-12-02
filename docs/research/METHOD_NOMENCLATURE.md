# Method nomenclature

## Current implementation and evidence

当前发布实现以 **Boundary-Constrained Path MeanFlow** 为路径生成器，包含
**Normalized MGDA Stage 2**、**598-point Visible Gate** 和
**Dual-Scale CSF-v2 Point-Cloud Obstacle Segmentation**。规划问题仍是固定窗口的粗糙地形全局规划。UAV 航线扫图是森林实验的观测来源。论文当前 Method 的范围是单次条件路径生成，主指标为 Safe@1。归一化 MGDA 属于验证门控的 Stage 2，Visible Gate 是另行报告的发布运行模式。

- **Stage 1** 学习从边界约束高斯源到可行示范的条件单步映射。示范拟合在物理坐标中审核曲率和稳定裕量，训练目标表达在任务规范坐标中。[Stage 1 实现](../../path_meanflow/training/stage1_flow.py)
- **Stage 2** 从一阶段生成器初始化，在部署点 $t=1,r=0$ 对禁区、稳定性和曲率反传。MGDA 对 F/S/K 中梯度范数高于求解阈值的目标归一化，再求组合方向，以 plain SGD 更新。固定验证任务和源噪声配对比较一阶段先验与二阶段候选，报告各约束的回归率及其分母。[Stage 2 实现](../../path_meanflow/training/stage2_mgda.py) · [成对验证](../../path_meanflow/training/stage2_validation.py)
- **Visible Gate** 在 200 个航点及 398 个线段内插点上检查掩码，用可见法向评估稳定裕量，用 1,001 点解析曲率评分。发布的多候选模式同时记录门控放行率与放行后的物理通过率。[门控实现](../../path_meanflow/inference/visible_gate.py)
- **Dual-Scale CSF-v2** 从点云提取障碍栅格，保留地形高程与法向作为独立通道。[分割实现](../../path_meanflow/geometry/pointcloud_seg.py)

发布权重有冻结开发验证和受控压力诊断记录。论文中的正式 Stage 2 准入沿用冻结研究协议。单源 **Safe@1** 统计首个候选通过比例，**Oracle Safe@K** 统计任一候选通过比例，用于覆盖诊断，**Gate release precision** 以实际放行数为分母。[发布证据清单](../../data/releases/MANIFEST.json) · [Stage 2 研究协议](STAGE2_RESEARCH_PROTOCOL.md)

## Required terminology

| Concept | Canonical term | 中文 |
|---|---|---|
| Geometric preprocessing | Canonical geometric path parameterization | 几何路径规范参数化 |
| Task frame | Task-canonical coordinate frame | 任务规范坐标系 |
| Path representation | First-order boundary-constrained B-spline representation | 一阶边界约束 B 样条路径表示 |
| Source path distribution | First-order boundary-projected Gaussian path prior | 一阶边界投影高斯路径先验 |
| Generated variable $y$ | Free path coordinates | 自由路径坐标 |
| Stage 1 | Conditional Path MeanFlow pretraining | 条件 Path MeanFlow 预训练 |
| Stage 2 | Direct differentiable physics fine-tuning with normalized MGDA | 归一化 MGDA 直接可微物理精调 |
| Runtime selection | 598-point Visible Gate | 598 点可见性门控 |
| Point-cloud preprocessing | Dual-Scale CSF-v2 Point-Cloud Obstacle Segmentation | 双尺度 CSF-v2 三维点云障碍分割 |
| Model output | Global geometric reference path | 全局几何参考路径 |

Keep theoretical dimensions symbolic. Report 44 free coordinates, 26 B-spline controls, and the 200/598/1,001 sampling counts with the implementation setup. A path parameter describes geometry. Physical timing belongs to the downstream controller.

## Symbol convention

- $c_{\mathrm{obs}}=(M_{\mathrm{obs}},m,S,G)$ denotes the local observation condition.
- $m=1$ denotes observed and traversable. $m=0$ denotes unknown or forbidden.
- $y_0\sim\mathcal N(0,I_r)$ and $y_1$ denote the source and demonstration free path coordinates.
- The subscript order follows generation. The training noise clock starts at the demonstration and uses $z_t=(1-t)y_1+t y_0$. One-step inference uses $(r,t)=(0,1)$.
- $D_c(y)$ is the condition-dependent affine path decoder. $p,p',p''$ are the analytic spline and its derivatives.

## Historical terminology

The research protocol retains **privileged constraint distillation**, the training-only **privileged path corrector**, **same-source bounded local improvement targets** and **feasibility reweighting (D/B+D)** as historical hypotheses or controls. Their notation includes $y^{\mathrm{cand}}$, $y^{\mathrm{ref}}$, $y^+$, $\bar w_i$ and independent source $z_i'$. Preserve those names when discussing the corresponding frozen experiments. [Historical Stage 2 protocol](STAGE2_RESEARCH_PROTOCOL.md)

Published checkpoints retain source tokens such as `gauge_fixed_*`, `task_midpoint_frame_*` and `uav_v3`. The reader translates these tokens to the current path representation, task frame and observation semantics. The pre-package code and tests remain available in the archive for audit reproduction. [Checkpoint reader](../../path_meanflow/training/checkpoints.py)
