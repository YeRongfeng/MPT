# 小车侧增量地形地图接入

本目录只实现小车端：接收已拟合的地形更新，合并本地地图，发布给 Path MeanFlow，并提供已有的 move_base/CAP 全局规划接口。无人机建图与地形拟合由对方负责。

## 森林/野外障碍与树木表示约定（情况 A，务必与无人机端确认）

无人机端回归 2.5D 高程和世界坐标系下指向上方的单位法向量。**请保留树木、树干、岩石、陡崖造成的真实高差和陡面法向量。** 请关闭会将树干从这些图层中消除、或用平坦地面填回的地面分割处理。交接时可对照原点云检查一段树干边缘：高程剖面应保留高差，法向量应随坡面倾斜。

`obstacle_mask` 叠加额外障碍、动态障碍或人工禁行区，发送原始占用范围。小车根据未知格和障碍格生成自由空间，再按 **0.2 m 车辆半径腐蚀一次**。未知格按下文的 NaN 约定发送。树干表面的法向量只表达局部坡度；需要明确禁止通行的位置应标入障碍层。

## 小车上的链路

```text
对方发布的 GridMap 更新块
  → terrain_receiver：按世界坐标合并
  → /full_grid_map：小车本地完整地形图
  → path_meanflow：GetPlan 服务
  → move_base 全局规划插件 → 现有 CAP
```

`terrain_receiver` 只依赖 NumPy、SciPy 和 ROS 消息，不加载模型。地图合并和模型推理在两个节点中，接收更新不必等待一次推理完成。默认最多每秒发布两次完整本地图，期间到达的更新仍逐条合并。完整地图仅在小车内部发布；跨设备传输可以只发送更新块。

## 发给对方的消息约定

当前按 ROS1 `grid_map_msgs/GridMap` 对接，话题默认为 `/uav/terrain_updates`。消息格式尚需与无人机负责人确认。

| 字段 | 约定 |
|---|---|
| `info.header.frame_id` | 与小车定位使用同一个实际地图坐标系，例如 `map` |
| `info.header.stamp` | 本次更新的有效时间，非零；同一格子的更新必须按时间前进 |
| `info.resolution` | m/cell；任务内固定。模型输入会重采样到 0.2 m/cell |
| `info.pose / length_x / length_y` | 更新块在地图坐标系中的中心和范围，轴与地图 frame 对齐 |
| 五个必需图层 | `elevation`、`normal_x`、`normal_y`、`normal_z`、`obstacle_mask` |
| 高程与法向量 | 高程单位 m；法向量在地图坐标系下表达，指向上方、长度为 1 |
| `obstacle_mask` | >0.5 表示障碍，0 表示非障碍；传入未经车辆半径膨胀的障碍层 |
| 可选 `update_mask` 图层 | >0.5 的格子覆盖旧值，其他格子保持原值；缺省时覆盖整个更新矩形 |

更新矩形中的格子必须落在同一张固定世界栅格上。可以扩展范围，但不能因裁剪或移动而改变格子物理位置。支持标准 GridMap 的循环缓冲区索引和行/列存储，不要求发送端先展开。

**没有更新与更新为未知是两个操作。** 不更新的格子使用 `update_mask=0`。需要撤销旧观测时，使用 `update_mask=1`，并将该格子的五个地形值设为 NaN。确认旧障碍消失时，发送有效地形及 `obstacle_mask=0`。新出现但未观测的地图空隙始终保留为未知。

接收端按格子保存更新时间；迟到的旧地图块不会覆盖较新的格子。全图快照也可以通过同一话题发送。**首次接入、节点重启或网络恢复后，需要对方重新发送当前完整地图，或重发所有有效地图块。** 接收端无法凭空恢复断线期间未收到的更新，单纯重连同一个 roscore 不足以补齐地图。不依赖 Header.seq 推断丢包，也不自动向尚未约定的远端服务发请求。

如果对方发生 SLAM 重置、回环重定位或整图坐标变化，应在任务暂停时先清空小车地图，再发送新坐标系下的全图。清空服务为 `/terrain_receiver/reset`，类型 `std_srvs/Trigger`。这只是地图清空接口，不承担停车或取消当前导航的职责。

## 只启动小车地图接收

先按 [README.md](README.md) 构建 ROS 包。两台机器需要连接同一局域网、同一 ROS master，并使用各自可被对方访问的 ROS_IP。共同 frame 名称还需要共同定位或已标定的坐标变换，接收节点不猜测两端 SLAM 的变换。

```bash
roslaunch mpt_path_planner terrain_receiver.launch \
  runtime_root:=/absolute/path/to/runtime \
  python:=/absolute/path/to/python3 \
  update_topic:=/uav/terrain_updates \
  map_topic:=/full_grid_map publish_rate:=2.0
```

## 同时启动小车地图接收与模型推理

从本次解包根目录执行，先按 README 构建并加载 catkin 工作空间。`MPT_PYTHON` 指向装好推理依赖的解释器。两条命令任选其一。

```bash
export MPT_RUNTIME="$PWD"
export MPT_PYTHON=/home/sdu/miniconda3/envs/vim/bin/python
roslaunch mpt_path_planner ugv.launch runtime_root:="$MPT_RUNTIME" \
  checkpoint:="$MPT_RUNTIME/models/path_meanflow.pth" python:="$MPT_PYTHON" \
  device:=cuda num_candidates:=16 curvature_limit:=1.6
```

```bash
roslaunch mpt_path_planner ugv.launch runtime_root:="$MPT_RUNTIME" \
  checkpoint:="$MPT_RUNTIME/models/path_meanflow.pth" python:="$MPT_PYTHON" \
  device:=cpu num_candidates:=8 curvature_limit:=1.6
```

在交付样例上，RTX 2060 的 K=16 中位耗时为 14.62 ms；i7-1165G7 的 K=8 在 launch 默认 1 线程下为 126.40 ms。两者均为常驻模型单次 `plan` 耗时。设置 `num_candidates:=1` 可切回 Bare。查看 `/path_meanflow/status` 可区分门控通过与回退；回退路径也会返回给 GetPlan 调用方。

这两个 launch 都不启动无人机节点、move_base 或车辆驱动。现有 CAP 接口配置保持不变；接收端也不修改 h/a/b。

| 小车接口 | 类型 | 用途 |
|---|---|---|
| `/uav/terrain_updates` | `grid_map_msgs/GridMap` | 输入的世界坐标地形块 |
| `/full_grid_map` | `grid_map_msgs/GridMap` | 合并后的本地图，latched；供当前推理入口读取 |
| `/terrain_receiver/status` | `std_msgs/String` | 合并数量、拒绝原因 |
| `/terrain_receiver/reset` | `std_srvs/Trigger` | 清空旧图，等待重新传图 |
| `/path_meanflow/make_plan` | `nav_msgs/GetPlan` | 起终位姿 → 全局路径 |

## 联调顺序

先以本机合成地图块验证合并、地图扩展、未知格子、旧更新和路径请求；再与对方确认上表消息格式，在两台电脑上验证同一地点的坐标和法向量方向。随后测试断线重发全图是否补齐地图。最后在实车记录的地图和位姿上检查路径，再接车辆控制。软件消息测试不代替实车定位与控制验收。
