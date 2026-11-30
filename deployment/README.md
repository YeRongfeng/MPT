# Path MeanFlow 实车部署

这套代码负责从地形图和起终位姿生成全局参考路径。当前接口按 ROS1 Noetic 整理，输出为 `nav_msgs/Path`，可通过 `nav_core` 插件接入现有 move_base/CAP。

小车增量地图接收代码及与无人机负责人的消息约定见 [UAV_UGV_MAPPING.md](UAV_UGV_MAPPING.md)。本目录的实现范围为小车侧。

## 12 月 1 日联调 · Clean Stage 2，u=7200

交付文件为 `path_meanflow_clean_s2_u7200_20261201.tar.gz`。内含权重、推理源码、ROS 包、部分观测森林样例和 `bundle_verification.json`。目标机需要安装下文的 Python 依赖，ROS 接入另需 Noetic 和 catkin。以下命令在归档所在目录开始，使用本机已验证的解释器；换机时将 `MPT_PYTHON` 改成目标环境的 Python。

```bash
tar -xzf path_meanflow_clean_s2_u7200_20261201.tar.gz
cd path_meanflow_clean_s2_u7200_20261201
export MPT_RUNTIME="$PWD"
export MPT_PYTHON=/home/sdu/miniconda3/envs/vim/bin/python
export LD_LIBRARY_PATH="$(dirname "$(dirname "$MPT_PYTHON")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$MPT_PYTHON" -m deployment.predict \
  --checkpoint models/path_meanflow.pth --map examples/forest_validation.npz \
  --start 31.27239612958615 -18.06795431869008 2.60413574098917 \
  --goal 17.731575991932228 -6.689165628435619 -0.4092308780514382 \
  --seed 20260843 --device cuda --num-candidates 16 --curvature-limit 1.6 \
  --output /tmp/mpt_forest_gate.json
```

这条命令在 RTX 2060 和参考 CPU 上都选中第 0 条，16 条中有 14 条通过。CPU 离线复查可将 `--device cuda` 换为 `--device cpu`。样例由冻结验证地形、原任务起终点、模拟航测覆盖和两处附加障碍组成。实际作业时换成同一世界坐标系中的实测地图和位姿。

完成下文 ROS 首次构建后，启动地图接收和推理服务。另一个已加载 ROS 环境的终端可用 `rostopic echo /path_meanflow/status` 查看每次请求的结果。

```bash
source /opt/ros/noetic/setup.bash
source ~/mpt_ws/devel/setup.bash
roslaunch mpt_path_planner ugv.launch \
  runtime_root:="$MPT_RUNTIME" checkpoint:="$MPT_RUNTIME/models/path_meanflow.pth" \
  python:="$MPT_PYTHON" device:=cuda num_candidates:=16 curvature_limit:=1.6
```

### 路径与门控结果

- 独立 CLI 和 Python API 默认 K=1。每次返回一条 200 点路径与曲率，沿用原设备随机源；JSON 保留 `physical_validation=not_performed`。
- ROS 默认 K=16。K>1 在 CPU 上按种子生成 K 份标准正态噪声，共享一次地形编码，并行执行 1-NFE。用 200 个路径点检查可见车辆中心掩膜和 yaw-v5 支撑裕量，用 1001 个解析采样点检查峰值曲率。JSON 的 `physical_validation=visible_observation_gate_only`，`visible_gate` 给出所选编号（从 0 开始）、通过数量、峰值曲率（m⁻¹）、最小可见支撑裕量（m）及掩膜违规点数。
- `gate_passed=false` 表示所有候选均未通过。CLI、Python 和 ROS 仍返回门控排序选出的回退路径；ROS 状态会显示 `passed=False`。现有 GetPlan 插件会转发这条路径，门控状态不会触发停车。未观测区域和采样点之间的障碍仍需实车感知与控制处理。
- 两种模式共用法向量符号转换、任务坐标、姿态归一化和遮罩噪声生成。旋转地图时，K>1 将禁行源格的插值权重置零，再归一化可见邻格的权重。K=1 保留原先的双线性插值，遮罩交界处的输入可能与 K>1 有差异。
- 训练侧原生回退 3/97（3.09%）。历史冻结验证的严格联合通过数为 Bare 345/942（36.6%）、Gate 所选路径 609/942（约 64.6%，沿用交付口径）。Gate 自身放行 619/942。三项有各自的分母与判定方法。此次解包验收只复查一张部分观测图。

### 常驻模型的实测延迟

单位为 ms，表中为中位数。计时从已裁剪的 NumPy 法向量和掩膜进入 `planner.plan` 开始，到拿到 CPU 路径、曲率及 K>1 诊断为止。地图裁剪、磁盘加载、ROS 通信另计。CUDA 每档同步预热 20 次、计时 100 次；CPU 每档预热 5 次、计时 20 次。逐次记录及 P95 见包内 `bundle_verification.json`。

| K | RTX 2060 CUDA | i7-1165G7，1 线程 | i7-1165G7，4 线程 |
|---:|---:|---:|---:|
| 1 | 10.87 | 63.73 | 33.73 |
| 4 | 12.11 | 91.73 | 43.18 |
| 8 | 12.78 | 126.40 | 52.97 |
| 16 | 14.62 | 188.93 | 74.42 |

ROS launch 默认使用 1 个 PyTorch CPU 线程。独立 CLI 可用 `--threads 4`。

## 文件与输入

| 文件 | 作用 |
|---|---|
| `deployment/inference.py` | 加载 checkpoint，一次推理并解码 200 个带航向的路径点 |
| `deployment/maps.py` | GridMap 解码、滚动缓冲区展开、地图裁剪与车辆占用范围处理 |
| `deployment/terrain_updates.py` | 按世界格子合并增量、扩展地图、处理未知与迟到更新 |
| `deployment/terrain_receiver.py` | 小车接收节点，发布合并后的本地 GridMap |
| `deployment/predict.py` | 用保存的地形图离线检查部署入口 |
| `deployment/ros_node.py` | 常驻模型，提供 `GetPlan` 服务并发布路径 |
| `deployment/ros/mpt_path_planner/` | ROS 包、启动文件及 move_base 全局规划插件 |
| `manifest.json` | 导出包中的模型来源、地图尺度及训练物理参数 |

**情况 A 森林建图约定**：无人机端须在高程和法向量中保留树干、岩石与陡崖的陡面，避免地面分割把它们压平。额外或动态障碍、人工禁行区叠加到原始障碍层，小车执行一次 0.2 m 腐蚀。

小车接收 20 m × 20 m、100 × 100 的物理地图。建图端按世界坐标发送指向上方的单位法向量 `(nx, ny, nz)`。小车的 Path MeanFlow 推理入口会把它换成 forest 权重训练时保存的分量 `(-nx, -ny, nz)`，再旋转到 24 m × 24 m、120 × 120 的任务坐标系。世界坐标中的稳定性验收使用原始法向量。

模型的第四个通道是车辆中心可行区。适配器把未知和障碍格标为禁行，再按车辆半径腐蚀一次。已测障碍格仍可提供法向量，用于相邻格的坡面插值，其禁行标记保留。

GridMap 必须有 `elevation`、`normal_x`、`normal_y`、`normal_z`、`obstacle_mask` 五层，坐标轴与其 header frame 对齐。障碍层 >0.5 表示障碍。输入应是测量得到的地形层；障碍膨胀由本适配器做一次，避免上游先膨胀后再次膨胀。点云到法向量/高程的建图继续使用实车建图模块。

每次以起终点中点为中心裁剪 20 m 窗口。起终点必须同时位于窗口内，坐标单位为 m，航向为 rad。超过窗口的远距离目标需要由任务层提供窗口内子目标；本入口会明确报错。

## 导出一份可搬运的代码与权重

在 MPT 仓库根目录执行。checkpoint 显式指定，便于选择 Stage 1 或 Stage 2。

```bash
python -m deployment.export_bundle \
  --checkpoint data/path_meanflow_forest_yaw_v5_clean_s2_20261130/stage2_best.pth \
  --output deployment/bundles/local_u7200_export --archive
```

导出目录包含推理依赖源码、`models/path_meanflow.pth`、ROS 包和 manifest。权重只保留模型及输入参数，优化器状态和数据集不参与打包。解压后，以下命令均从导出目录执行。在完整 MPT 仓库中，则从仓库根目录执行。

## Python 环境

参考环境为 Python 3.10、PyTorch 2.1.1、torchvision 0.16.1。目标机先安装对应 CPU/CUDA 的 PyTorch 与 torchvision，再安装 `deployment/requirements.txt`。参考机器使用 CUDA 11.8 版本。ARM/Jetson 需要使用与目标 JetPack 匹配的 PyTorch 构建，再验证该 checkpoint 的推理。

ROS 包使用系统 Noetic 构建，推理节点使用上述 Python 环境。启动前 source Noetic 和 catkin 工作空间，使 ROS 的 Python 消息包位于 PYTHONPATH。

当前电脑的 vim 环境需要在启动 Python 前设置以下动态库路径，否则 timm 依赖的 Pillow 会报告 GLIBCXX 版本错误。

```bash
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

该绝对路径只适用于当前电脑。目标机应使用自己的环境路径。

## 先用保存的地图验证

地图 NPZ 包含上述五层、递增的格子中心坐标 `x/y`，以及字符串字段 `metadata_json`，其中至少包含 `frame_id`。这与已有 `capture_grid_map.py` 保存的格式一致。

```bash
python -m deployment.predict \
  --checkpoint models/path_meanflow.pth \
  --map /absolute/path/to/terrain.npz \
  --start 1.0 2.0 0.0 --goal 7.0 4.0 0.5 \
  --device cpu --output /tmp/path_meanflow_path.json
```

路径输出坐标与输入地图同 frame。输出 JSON 记录裁剪中心、地图准备耗时、生成耗时和随机种子。`physical_validation=not_performed` 表示输出是模型预测，尚未通过完整物理验收。

## ROS1 接口

在解包目录设置好上文的 `MPT_RUNTIME` 后，首次构建使用系统 Noetic 的动态库。若已有工作空间链接指向旧包，请先确认链接目标并切换到本次解包目录。

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/mpt_ws/src
ln -s "$MPT_RUNTIME/deployment/ros/mpt_path_planner" ~/mpt_ws/src/mpt_path_planner
cd ~/mpt_ws
env -u LD_LIBRARY_PATH bash -c 'source /opt/ros/noetic/setup.bash && catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3'
source devel/setup.bash
```

启动推理服务。其中 `python` 填目标机器安装了上述模型依赖的解释器。

```bash
roslaunch mpt_path_planner inference.launch \
  runtime_root:=/absolute/path/to/runtime \
  checkpoint:=/absolute/path/to/runtime/models/path_meanflow.pth \
  python:=/absolute/path/to/python3 \
  map_topic:=/full_grid_map device:=cpu
```

| 接口 | 类型 | 含义 |
|---|---|---|
| `/full_grid_map` | `grid_map_msgs/GridMap` | 地形图；可通过 `map_topic` 改名 |
| `/path_meanflow/make_plan` | `nav_msgs/GetPlan` | 请求中明确指定起终位姿 |
| `/mpt/global_path` | `nav_msgs/Path` | 最近一次预测路径，可在 RViz 检查 |
| `/path_meanflow/status` | `std_msgs/String` | 运行状态和失败原因 |

`GetPlan` 的 start/goal 必须与 GridMap 使用同一 frame。本节点不进行 TF 推断，move_base 插件传入的位姿已由 move_base 表达在全局坐标系中。请求的 tolerance 不放宽起终点，模型按指定位置与航向生成路径。

若输入是无人机发来的地形更新块，用 `ugv.launch` 替换 `inference.launch`，同时启动小车地图接收与推理。更新话题默认为 `/uav/terrain_updates`，接收端合并后向 `/full_grid_map` 发布本地完整地图。只接收地图时使用 `terrain_receiver.launch`。覆盖规则与重连要求见上面的消息约定。

接 CAP 时，将 `config/global_planner.yaml` 的两项配置加载到实车 move_base 的命名空间；其局部规划器继续使用实车现有 CAP。插件每次 makePlan 都向模型请求新路径，避免复用仿真中预先保存的路径。这里的 launch 只启动推理服务。

## 实车接入时需要确认

需要提供实车的 ROS 版本、CPU/GPU 型号、地图话题及五个层的实际含义、地图 frame、move_base 的全局 frame，以及 CAP 的配置来源。上述输入接口核对后，先用实车记录的地图和位姿验证，再在 RViz 检查路径。

本次验证覆盖解包推理和可见观测筛选。实际控制仍需用车载感知确认可执行性，并在车上验收定位、控制与停车。训练中的 h/a/b 与曲率记录在 manifest 中，不会自动覆盖 CAP 或实车参数。

## 本机验证记录

2026-11-22 已完成 CPU 权重加载和生成，与原评估入口在相同输入及随机源下的路径、曲率逐项一致。地图接口测试覆盖非零世界坐标、未知区域、实体障碍、地图外区域和起终位姿。ROS 包在 Noetic 下编译通过，并在隔离 ROS master 上通过了实际 GridMap→GetPlan→Path 消息测试，包含非零地图中心、滚动缓冲区、错误 frame 拒绝和后续请求恢复。这些记录验证代码接入，不证明车辆执行安全性或导航成功率。

2026-11-23 新增小车增量接收节点。16 项单元测试及 Noetic 构建通过；隔离 ROS 测试通过两个地图块合并为 40 m 地图、循环缓冲区解码、障碍/未知更新、迟到更新保护、200 点模型路径请求，以及清空地图后拒绝规划、重发全图后恢复规划。记录见 `deployment/ugv_verification_20261123.json`（导出包中位于根目录）。这次测试使用合成地形、CPU 和独立 ROS master，未启动 move_base 或车辆驱动。
