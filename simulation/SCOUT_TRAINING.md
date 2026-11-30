# Scout 新数据的训练迁移

2026-10-21 当前正在训练的是另一条 **forest legacy格式 + 新h/a/b + 曲率1.6** 主线，
不是下文的Scout三维点云cost分支。Stage 1已完成20轮，端点Stage 2已启动并预计算
全部200张稳定性地图。详见[当前Stage 2记录](diagnostics/forest_stage2_20261021/REPORT.md)。
下文关于默认legacy曲率2.1、未启动训练的说明保留为20261019历史状态，不是当前配置。

当前完成 **Stage 1目标迁移、端点Stage 2物理cost/硬检查迁移及CPU前后向预检**，不是训练完成、方法正式准入或车辆执行安全标定完成。随机区间版本继续搁置，没有启动正式训练或全量生成。

2026-10-20：按用户要求恢复原搜索/优化配置，完整`generation_contract`已同步更新。本文20261019两条合成样本及预检报告保留为历史证据，不代表当前完整协议的数据加载预检；旧Scout样本不会被当前协议默认为同一批数据。物理cost及目标转换算法未在此次参数恢复中修改，详见[生成配置说明](SCOUT_DATA_GENERATION.md)。

## 新旧协议分开

`train_flow.py --data_protocol scout`选择新数据协议，支持`stage1`和`stage2 --stage2_objective direct_endpoint`，也支持显式完整流程；必须提供独立的`--fileDir`及相应数据/初始化检查点。Scout随机区间训练仍被拒绝。默认`legacy`保留旧数据、2.1曲率及其历史行为。新旧检查点不能交叉续训，旧baseline评估器也会拒绝Scout模型；新Scout评估使用端点流水线的物理分支。

Scout Stage 1 实际使用：

- 与生成器相同的完整 `generation_contract` 和 `geometry/scout.py` 车辆几何。
- 物理坐标下朝上单位法线，只做 canonical 空间变换和水平向量旋转，不做旧 nx/ny 反号解码。
- 复用已验收的控制点曲线，不再用100点查看轨迹重新拟合。**修正前轮发现的基底差异：**44维坐标虽然对平面刚体变换不变，但白化基底依赖解码器的积分网格。生成器按路径长度使用1001、1081等点，生产模型固定200点；直接原值交给模型会略微改变曲线。现在从原始稠密路径恢复生成器点数，解出其控制点，再编码到生产模型的200点基底。数值坐标允许变化，目标控制点必须保持一致；示范语义已升为`scout_saved_controls_reencoded_fixed200_no_refit_v2`，不能续接旧Scout v1目标语义。
- 对存储目标独立检查1001点解析曲率，按1.6 m⁻¹验收。训练中的示范曲率诊断和可选端点曲率辅助项也使用1.6；旧批次仍使用2.1，未全局修改旧常量。
- `valid_mask`、`observed_mask` 和至多0.3 m局部插值支持共同决定已知区域。路径专属 mask 不能把未知区域恢复成可行区域。
- 观测 mask 使用 **0.5903725631 m 保守包络半径**：从导入模型所有有体积碰撞体的base-frame AABB计算外接球，再取其水平投影。它覆盖任意姿态下的碰撞体，但比真实yaw相关投影更保守，可能拒绝本来能通过的狭窄区域。**这是观测覆盖处理，不是新的真实车宽，也不是用圆形代替三维碰撞 cost。**
- mask检查使用实际44维目标解码出的1001点曲线，而不是另一个旧 B 样条拟合器的结果。

检查点记录新数据协议、示范目标语义、几何、曲率和mask包络定义。`--vehicle_radius_meters` 的旧默认值不用于Scout分支，Scout由上述共享包络决定。

Stage 1 仍是示范学习，本轮没有给它新增三维物理 loss。输入仍为 `[nx,ny,nz,mask]`；保存的三维碰撞验收是示范来源，不表示模型输出已自动获得物理安全保证。Scout噪声诊断只报告曲率合法性变化，不将旧中性ESDF检查称为Scout物理合法性。

## 已执行的预检

当前Stage 1产物：[修正后的preflight.json](diagnostics/scout_training_20261019/fixed_controls_final/preflight.json)。输入仅为之前生成的两条合成平地train样本，没有读取真实validation/final数据。前轮[旧报告](diagnostics/scout_training_20261019/preflight.json)保留为历史：其“坐标逐元素相同”不充分，不能作为生产模型解码曲线一致性的证明；当前检查已改为控制点保持。

| 项目 | 结果 |
| --- | --- |
| 读取目标 | 2/2，源积分点数1001、1081；转换到固定200点解码基底 |
| 目标控制点最大变化 | 两条均为0（本次float32计算结果，不是一般误差定理） |
| 输入形状 | 每条4×120×120；目标22×2 |
| 目标最大曲率 | 1.020719、0.940091 m⁻¹，均低于1.6 |
| 坐标变换最大位置误差 | 约1.39×10⁻⁶ m、1.43×10⁻⁶ m |
| 稠密目标观测mask | 2/2通过 |
| 小模型诊断loss | 0.07655953，有限 |
| 反向传播 | 98组参数梯度均有限 |
| optimizer更新 / GPU使用 | 0次 / 无 |

诊断使用生产架构的小实例：1层、d_model=64、4头；端点曲率辅助权重0.1只是覆盖该代码路径的预检设置，**不是选定的正式训练超参数**。随机初始化输出的端点曲率通过率为0，不能把目标通过误写成已训练模型通过。未创建模型检查点，未运行完整训练。

本轮113项针对性回归全部通过，覆盖三维cost、可变生成积分网格、MGDA活动目标、批次/多source映射、新Stage 2检查点往返及旧训练行为。前轮96项回归保留为历史结果。多进程测试在允许本机进程通信的执行环境下运行；最初的沙箱套接字权限失败未计为通过，该挂起进程已清理。

使用本机现有vim环境复现（输出目录需为新的目录）：

```bash
LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib \
MPLCONFIGDIR=/tmp/mpt-mplconfig OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
CUDA_VISIBLE_DEVICES='' PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
/home/sdu/miniconda3/envs/vim/bin/python -m simulation.check_scout_training \
  --data-root simulation/diagnostics/scout_generation_integration_20261019/synthetic_v8/dataset \
  --split train --max-samples 2 \
  --output-dir simulation/diagnostics/scout_training_new_preflight
```

本机vim环境需要优先加载自身libstdc++，否则SciPy/Pillow可因系统库缺少GLIBCXX_3.4.29而导入失败；只在该命令设置路径，没有修改系统库或安装依赖。sem-map环境直接导入训练流水线还缺TensorBoard，原有local-runtime脚本另有处理；本轮最终前后向和回归测试使用vim。

## 端点Stage 2物理分支

实现：`geometry/scout_cost.py`，接口接入`posterior_pipeline._direct_cost_forward`、训练循环、评估与检查点。特权地图只在训练/评估侧按`scout_env_path`载入并缓存，不作为新网络输入；不读取或生成旧h=15的yaw-ESDF。

三个未加权目标为：

- **F：禁区。**真实三维碰撞体相对留存XYZ点云的碰撞、整车已知地图覆盖、保守观测mask与边界。硬碰撞沿用生成器的box/cylinder/sphere、1 cm点云padding，以及轮胎在局部支撑平面2 cm带内的正常接触豁免；高于车体的树冠不直接压成二维障碍。软碰撞采用各碰撞体内归一化穿入量的乘积，并另加2 cm软作用带，保证在可行的XY运动方向上产生有用梯度，而不是照搬垂向最近出口距离。该软项不是精确欧氏ESDF，也不是新增的硬安全距离。
- **S：支撑与坡度。**使用真实h/a/b=0.2262438108/0.249/0.29153 m、实际yaw和物理法线计算重力投影余量，并独立施加39°候选坡度限制。余量必须严格大于0；不再使用旧0.15 m yaw-ESDF裕度。
- **K：解析曲率。**在生产模型的同一控制点上采样1001点，按1.6 m⁻¹做硬检查；软项沿用稳定代数裕度与log1p，并保留1 mm采样段尺度的退化惩罚。硬检查额外拒绝零切向速度的退化曲线。这里的`speed`是对几何路径参数的导数，不是车辆m/s，不引入未经定义的物理时间/加速度loss。

物理姿态采样进一步加密到位置间隔≤0.05 m、yaw间隔≤2°，其插值仍可反向传播。KD-tree只负责选取局部候选点，不对离散候选集合求导；候选半径包含全部碰撞体和软作用带。已知区域检查使用各实际姿态下碰撞体角点的XY包围盒及栅格覆盖，与生成器一致；观测mask仍额外使用保守包络。

F/S/K按最坏5%采样汇总。Scout MGDA只协调**仍有正违规代价且参数梯度非零**的目标；已满足目标的零梯度不应让其他违规目标的组合梯度变成零。全部满足或全部无响应时组合为零，并记录活动目标数量。默认legacy的原始三目标MGDA行为不变。新分支没有Stage 1锚点loss、额外端点支路、replay或近端约束。

检查点保存独立的`scout_endpoint_true_support_slope_3d_points_fixed_controls_v1` cost定义；恢复时核对完整定义。Scout保留冻结环境划分、固定source及初始Stage 1配对基线；`best`还需通过配置的单约束/strict回归上限（默认5%），否则仅保留`last`，不因平均cost下降而绕过准入。该工程实现不意味着Stage 2已经通过正式研究协议。

### Stage 2 CPU预检结果

产物：[stage2_preflight.json](diagnostics/scout_training_20261019/endpoint_stage2_final/stage2_preflight.json)。仅一条合成train条件、一个source、随机初始化小网络，**不是正式validation或模型效果结果**。

- F=0、S=0、K=0.09215862；输出最大曲率4.4112>1.6，所以当前样本严格不合法。
- MGDA权重(F,S,K)=(0,0,1)，组合梯度范数2.47733，98组梯度均有限；已满足目标没有压住曲率的有效梯度。
- 评估分支成功返回碰撞、支撑、坡度、覆盖、mask、曲率、端点yaw及总合法性，并保留配对回归分母；这些单样本值不能外推为成功率。
- optimizer更新0次、GPU使用0次，没有读取正式validation/final或生成模型检查点。单元测试中的检查点只在临时目录做保存/恢复，不执行参数更新。

使用上述同一命令环境，运行`python -m simulation.check_scout_stage2 --data-root <新数据根目录> --output-dir <新的诊断目录>`可做该预检；它固定只读取train，不启动训练。正式大batch/GPU的内存与吞吐尚未测试。

## 正式训练前还缺什么

1. 工程链已接通，但只完成合成小样本检查；下一步应先审核少量真实地形产样，再确定正式训练数据范围、划分和预算。
2. 两条合成train样本不是正式数据集，没有新建假validation来凑训练链。真实地图产样质量、按地形隔离的train/validation划分、数据量和磁盘位置仍需确定。
3. 20261019的曲率1.5/1.6方案已恢复为原优化设置1.6、独立验收仍1.6；其执行能力仍是候选，左右转仿真异常和粗糙接触验证未解决；`full_dataset_ready=false`保持。训练入口迁移不等于安全标定通过。
4. 全量数据生成与GPU训练需要单独明确范围和预算；本轮未启动。旧数据、旧检查点和冻结评估结果未改写。
