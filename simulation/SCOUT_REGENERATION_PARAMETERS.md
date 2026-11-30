# Scout 新数据集与重训：参数依据

日期：2026-10-19。后续路线按“确认仿真模型 → 独立重新生成数据集 → 重新训练”准备，不再以修补旧数据作为主方案。

**当前已核实几何、质量和离线导入配置；运动包络与安全设计项尚未全部确定，因此还没有启动全量生成或训练。**

## 1. 核对的是哪个模型

入口：`simulation/ros_ws/src/mpt_simulation_bridge/launch/map_my_headless.launch`。

当前 ROS overlay 将 `scout_simulator` 解析到 `/home/sdu/yrf/src/Scout_simulation_env`；启动文件通过 xacro 展开 `urdf/scout/scout_v2.xacro`，使用默认 `accessories.urdf.xacro`，包含 VLP-16、相机和 Hokuyo。世界文件为 `/home/sdu/yrf/src/sim_environment_arranger/world/map_my/map_my.world`。

本轮重新展开模型，使用本机 `gz sdf -p` 转换 URDF 和 world，核对了 Gazebo 固定关节合并后的碰撞数量与总质量。没有启动 Gazebo server，未把离线转换当作本轮动态实测。

机器可读记录：[`scout_contract.json`](diagnostics/scout_contract_20261019/scout_contract.json)。

导入快照：[`robot.sdf`](diagnostics/scout_contract_20261019/robot.sdf)、[`world.sdf`](diagnostics/scout_contract_20261019/world.sdf)。

## 2. 可以从模型直接确认的参数

单位：米、千克、秒、弧度。车体坐标 x 向前、y 向左、z 向上。

| 参数 | 数值 | 使用方式 |
| --- | ---: | --- |
| 整车质量（含默认附件） | 232.955 kg | 与转换后 SDF 总质量一致 |
| base_link 中重心 | (0.00061428, 0, -0.00854619) m | 质量加权，不用外壳几何中心代替 |
| 平地重心距接触平面高度 | 0.22624381 m | 准静态倾覆判断中的 h |
| 前后接触中心半距 | 0.249 m | body x 方向支撑半距 |
| 左右接触中心半距 | 0.29153 m | body y 方向支撑半距 |
| 轴距 / 几何轮距 | 0.498 / 0.58306 m | 不等于控制插件的有效转向参数 |
| 轮半径 / 轮宽 | 0.16459 / 0.11653 m | 采用 collision cylinder，而非 visual mesh |
| 主底盘长 × 宽 × 高 | 0.925 × 0.380 × 0.210 m | 还需包含第二个底盘碰撞盒与附件 |
| 整车平地碰撞外廓长 × 宽 × 高 | 约 0.925 × 0.699590 × 0.556490 m | 高度包含传感器，不是重心高度 |
| 平地最低非车轮碰撞体高度 | 0.13779 m | 仅静态模型离地高度，不是动态越障能力 |

URDF 与转换后 SDF 均有 10 个 collision，其中 1 个为 VLP 的零半径球占位；9 个有体积的碰撞原语参与外廓计算。完整体积、各自尺寸、在 base_link 中的变换和包围盒均存入 JSON。

共享的准静态与 XY 筛查几何仍在 `geometry/scout.py`。前后支撑半距小于左右支撑半距，不能继续按旧 min_edge/max_edge 的大小排序代入。准静态稳定性按实际 yaw 下重力投影是否位于接触中心矩形内部判断，不能承诺包含滑移、悬空或动态载荷。

二维六块轮廓可用于保守筛查，但新数据生成的碰撞定义需要包含三维高度。完整碰撞体记录用于避免把高于车身的树冠或可通过的离地间隙仅凭 XY 重叠一律判成碰撞。车轮正常支撑地面的接触也不能与车体/障碍碰撞混为一类。

## 3. 接触参数不能只看源码数字

本轮发现了实际的导入配置差异：

| 对象 | 源码里写的值 | 离线转换后的碰撞体与本机 schema 解析 |
| --- | --- | --- |
| 四个车轮摩擦 | mu1=10、mu2=10 | 未写入 wheel_link collision；缺省 mu=mu2=1 |
| 地形摩擦 | mu=mu2=99999999 | surface 写在 link 下而非 collision 下；碰撞体缺省 mu=mu2=1 |
| 车轮接触刚度 kp | 1e7 | 未写入车轮 collision，schema 默认 1e12 |
| 车轮 min_depth | 0.01（另有直接写入 URDF collision 的 0.001） | 转换后未进入 surface/contact/ode，schema 默认 0 |

原因证据：URDF 中四组 `<gazebo reference="front_left_wheel">` 等引用的是 **joint 名称**，不是 `front_left_wheel_link` 等 link 名称。实际输出的轮胎 collision 没有这些 surface 设置。world 中较大的摩擦值位于 link 级 surface，实际 collision 自身的 friction/ode 为空。

上述缺省值来自本机 `/usr/share/sdformat9/1.7/surface.sdf` 和 `collision.sdf`，JSON 对每个字段标明了是输出 SDF 显式值还是 schema 默认值。它们是导入描述的解析结果，不是动态附着系数实测值，也不能排除未来运行时覆盖。

**本轮基准保持当前导入模型，不擅自改摩擦标签。** 不能在新数据生成器中单独按“摩擦为 10”处理，却继续在当前导入配置下评估。如果之后决定让源码的 mu=10 真正生效，必须先修改仿真配置并重新标定，再重新确认数据集参数。

世界动力学配置已核对：ODE；重力 `(0,0,-9.8) m/s²`；步长 0.001 s；目标更新率 1000 Hz。目标更新率不是实际运行速度保证。

## 4. 驱动参数与尚需确认的项

插件当前保留 `wheelSeparation=4`、`wheelDiameter=0.32918`、`updateRate=100`、`torque=1000`。这里的 4 是插件指令映射参数，不能直接替换成几何轮距 0.58306，也不能当作车体尺寸参与支撑或碰撞计算。

以下项目在 JSON 中明确为未确定，而不是填入未经验证的“物理值”：

- 作业速度、加速度/制动包络、滑移转向指令到实际运动的响应；需要固定执行控制器和速度策略后实测。
- 可稳定跟踪的曲率范围；滑移转向的轴距不能推出唯一的有限曲率上限。原 2.1 m⁻¹ 是旧规划/训练协议数值，不是已确认的 Scout 物理极限；本轮仅修正了 `map_config.py` 的误导性注释，没有改旧值。
- 支撑余量、障碍净空、终点朝向容差；这些是需要明确选择并验证的设计项，不是 URDF 直接给出的量。尤其不能将旧 XY-yaw ESDF 的 0.15 m 阈值直接套给新的重力投影余量。

下一阶段应在当前导入接触模型下，固定控制器，以短程直线/制动、圆弧和 S 弯以及代表性坡面测试确认执行包络；同时记录 cmd_vel 和实际位姿/速度，不能只看控制器配置的 max_vel。测试不能通过修改轨迹或放宽终点要求事后转成成功。

## 5. 新数据生成、训练、评估共用的约定

1. **新目录、新 manifest、新训练输出。** 保留旧数据、检查点和旧协议结果作为历史对照；不得将新旧车辆定义混入同一缓存或续训目录。全量样本数、场景划分、磁盘位置和训练预算在正式启动前另行确认。
2. **统一物理法线。** 新地图存储物理坐标下归一化、整体朝上的法线；不再做 nx/ny 单独取反的旧编码。训练与仿真推理使用同一约定；旧解码器只供读取旧数据。
3. **保留不同地图层。** 保存高程、物理法线、实体障碍/高度或对应三维源点云、observed_mask 与 valid_mask。不得把有限法线当作无障碍，不得把 observed_mask 直接当成实体障碍图。
4. **按整车与实际 yaw 生成和检查路径。** 起终点生成时就检查完整车体、已知地图覆盖及支撑合法性；不能只检查端点中心的小圆，不能等路径生成后再掩盖不可行端点。
5. **地图覆盖整车。** 轨迹中心在裁剪范围内不代表车体也在范围内；需在源地图中保留足够覆盖，或拒绝超出已知地图的任务/路径。
6. **同一物理定义用于三个入口。** 数据生成规划器、训练 cost 与评估调用一致的车辆尺寸、坐标、法线和约束；CAP 的调优参数不能作为独立真值。先接通这三个入口，再用少量新生成样本验证，最后启动全量生成和训练。

20 m 窗口、0.2 m 栅格、36 个 yaw bin 暂作为沿用的表示设置记录，不伪装为从车辆模型推导出的参数。旧冻结 final test 不用于选参数或调新生成器。

## 6. 本轮验证与复现

24 项针对性测试通过：5 项模型导入/三维碰撞体/接触来源测试，加 19 项 Scout 几何与姿态测试。源模型的 collision 数量与 SDF 一致，总质量相同；模型几何与共享配置匹配。

```bash
source simulation/ros_ws/devel/setup.bash
/usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/test_scout_drive.py \
  --prepare-only --output-dir simulation/diagnostics/scout_contract_20261019

MPLCONFIGDIR=/tmp/mpt-mplconfig OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  /home/sdu/miniconda3/envs/sem-map/bin/python -m simulation.export_scout_contract \
  --urdf simulation/diagnostics/scout_contract_20261019/scout_original.urdf \
  --world /home/sdu/yrf/src/sim_environment_arranger/world/map_my/map_my.world \
  --output-dir simulation/diagnostics/scout_contract_20261019

MPLCONFIGDIR=/tmp/mpt-mplconfig OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  /home/sdu/miniconda3/envs/sem-map/bin/python -m unittest \
  tests.test_scout_contract tests.test_scout_constraints -v
```

本轮没有修改 yrf 中的仿真模型/摩擦参数、数据生成器或任何原训练数据，也没有运行全量生成、训练或新动态标定。JSON 的 `ready_for_full_dataset_generation` 仍为 `false`，以明确区分“几何已确认”与“全部生成参数已冻结”。

## 7. 后续动态标定尝试（同日）

在上述离线模型核对之后，完成了 116 次独立 Gazebo 光滑坡面、静止/0.1 m/s 直行试验。过程和全部结果见 [有效支撑参数标定报告](diagnostics/scout_support_calibration_20261019/REPORT.md)。

固定 h=0.22624381 m，拟合得到候选有效 a=0.15139604 m、b=0.17725497 m；**这不是新的真实几何尺寸，且未通过留出验收**。32 次留出试验中，候选允许 28 次，其中 1 次在零指令静置后速度超出预设容差。因此不将该候选用于新数据生成或训练，几何共享配置和 `ready_for_full_dataset_generation=false` 均保持不变。此次试验也没有确认曲率上限或粗糙地形安全包络。

## 8. 参数细化后的局部推荐（同日，新增 88 次试验）

详见 [支撑/滑移参数细化报告](diagnostics/scout_support_refinement_20261019/REPORT.md) 和 [机器可读结果](diagnostics/scout_support_refinement_20261019/refinement.json)。上轮 116 次（含旧验证）已全部归入本轮开发证据；新增开发 48 次，再冻结候选并进行 40 次新验证。

推荐保留真实 **h=0.2262438108 m、a=0.249 m、b=0.29153 m，同时增加坡度≤39°约束**。新补测 39°、40° 各 16/16 通过，41° 为 15/16；按预先声明的规则从完整通过的 40° 减去 1° 工程余量。40 次新验证中，该联合判据允许的 32 次全部通过。

若接口必须只用 h/a/b，39° 运行范围内的最大面积有效矩形为 **h=0.2262438108 m、a=0.1290874413 m、b=0.1293942176 m**。这不是实际碰撞尺寸；新验证中其允许的 16 次全部通过，但比推荐的联合判据更保守。

两者仅通过当前模型、光滑平面、1 s 静置加 3 s 测量、静止或 0.1 m/s 直行的局部验证；不能将 39° 称为翻覆极限或长期安全保证。原训练参数、共享真实几何和全量生成准备状态均未改动，尚需确认转向/曲率、速度策略与粗糙地形等项。

## 9. 网页生成链改造（同日，后续工程进展）

已接入独立 Scout 候选配置、物理法线、整车三维点云准入，以及原始轨迹和44维训练曲线的分别验收。原训练/数据未迁移；旧训练 loader 拒绝新协议，避免混用旧物理定义。实现说明见 [SCOUT_DATA_GENERATION.md](SCOUT_DATA_GENERATION.md)。

14项针对性测试及C++编译通过，但最新合成平地集成检查10次尝试仍保存0/目标2条：8次长度拒绝、1次ALM未收敛、1次解析曲率超限。**候选配置未通过产样验收，仍不能启动全量生成或训练。** 全部失败记录及后续边界见 [集成检查报告](diagnostics/scout_generation_integration_20261019/REPORT.md)。

## 10. 生成代码问题修复（同日，后续）

第9节是初次集成截至v6的历史结果。随后定位并修复：零速转向NaN污染搜索队列、精确终点yaw的展开顺序、缩放残差误判收敛和跨轨迹罚因子残留。没有放宽参数门槛。固定平地前端回归从50.16 m绕行恢复为11.75 m；v8两次规划均一次成功，保存两条，独立物理与训练曲线复核通过。见 [修复报告](diagnostics/scout_generation_integration_20261019/FIX_REPORT.md)。

这解决了本轮代码/平地产样问题，不代表转向或粗糙地形安全已完成标定；全量数据准备标记与旧训练入口隔离保持，未运行训练。

## 11. 首轮曲率确定尝试（同日）

按0.1 m/s候选速度完成43次合成平地诊断：7次输入输出识别、24次固定圆弧/S弯参考跟踪、12次低层速度/角速度闭环圆弧。两种专用诊断控制均未识别出满足预定连续通过规则的候选；它们不是CAP正式评估，不能据此给出车辆物理曲率极限。

当前结论为`recommended_curvature_m_inv=null`。既有1.6 m⁻¹仍是未验证候选，未改参数。需要先明确最终速度/控制器并统一执行映射，不能靠调小曲率或直接改几何轮距来替代。详见 [曲率诊断报告](diagnostics/scout_curvature_20261019/REPORT.md) 与 [机器可读结论](diagnostics/scout_curvature_20261019/conclusion.json)。

## 12. 修正曲率标定口径：模型与平地开环（同日）

第11节混合了执行控制器的跟踪能力，不能用来定义车辆机械曲率极限。本轮单独核对模型并做18次平地恒定输入试验，不用CAP、路径跟踪或PI，不在坡面上定曲率。

四个轮关节均连续旋转，无声明的轮速上限或最大转角，无法从轴距得到唯一有限机械曲率上限。平地实际速度约0.1 m/s时，左右各3次重复的平均拟合半径分别为0.510–0.579 m、0.200–0.213 m，均比曲率1.6对应的0.625 m更紧；但有2.8–3.9 cm径向波动，未通过冻结的1 cm稳态圆判据。全部18次完成、0次中断、0次严格稳态通过，**没有取得已验证曲率上限**，也不表示车辆不能转弯。

在v=0.1 m/s、κ=1.6时，理想平地惯性项只使合力投影横移约0.37 mm，远非模型侧翻边界；这不覆盖滑移/粗糙接触等问题。保留规划1.5、验收1.6作为工程候选，未改配置，不能称本轮标定通过值；也没有证明原2.1物理不可行。详见 [平地开环报告](diagnostics/scout_steady_curvature_20261019/REPORT.md)。全量准备状态仍为false。

## 13. Stage 1新数据入口迁移（同日）

已增加显式Scout协议分支：读取物理法线、复用已验收44维目标、不按旧2.1重新拟合；按1.6做曲率检查和可选辅助loss，观测mask使用0.59037 m保守整车包络并保留未知区域。旧协议/旧数据/旧检查点不变，禁止跨协议续训或误用旧评估。两条已有合成train样本的CPU数据→loss→反向传播检查通过，98组梯度有限，optimizer更新0次。

这只完成Stage 1工程迁移，不是正式训练、三维物理cost迁移或安全验证。Stage 2仍禁止新协议进入旧cost；没有运行全量生成/GPU训练，全量准备状态保持false。详见[训练迁移说明](SCOUT_TRAINING.md)。

## 14. 端点Stage 2物理迁移与目标基底修正（同日）

第13节为前轮状态。本轮修正生成积分点数1001/1081与生产解码器200点的白化基底差异，保持源控制点不变后重编码，而非重新拟合；两条已有合成样本的控制点最大差为0（float32本次结果）。原“44维原值相同”不能替代解码一致性检查，旧预检产物保留并标明此限制。

新Scout端点cost/硬检查已接入真实支撑余量、39°候选坡度、真实三维碰撞体和留存点云、观测/已知覆盖，以及1001点解析曲率1.6。正常轮地接触保留，高树冠不压成地面禁区；Scout的MGDA排除已满足/零梯度目标，避免平地支撑零梯度抑制其他违规目标。新分支的训练/评估/检查点已接通，旧协议不改。

随机初始化小模型的一条合成train样本端点cost为0.09215862，违规来自曲率；MGDA组合梯度范数2.47733、98组梯度有限，optimizer更新0次。只证明计算链可运行，不是训练效果或安全结果。仍未运行全量生成、GPU训练或正式validation/final；全量准备状态false。见[当前训练迁移记录](SCOUT_TRAINING.md)。
