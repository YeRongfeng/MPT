# Task 15A · Gazebo Step 2A 验收

本次完成 **21/21** 个 ODE 闭环执行。CAP 有 **3/3** 题完成闭环采集，**3/3** 题输出非零速度，严格跟踪候选 **strict_v2** 达到锁定条件。配置已写入 configs/eval/gazebo_benchmark.yaml。

三题在闭环前按固定开发种子、离线几何及 Gate@16 放行择定。每臂执行一次，证据标签为 simulation_preliminary_diagnostic。报告中的轨迹和物理指标均来自本批 Gazebo ODE 执行。

## 坐标与感知

Gazebo 的 map_my 模型、link、保存的世界位姿为零，SDF mesh 缩放为 (1, 1, 1)。DAE 内部包含 Z-up 旋转和 0.0800866 米尺度变换。PCD 已在世界坐标中，使用恒等变换。NPZ 按其自带的 XY 栅格中心重采样至 [-10, 10]² 的 0.2 m 任务网格。

| 来源 | X / Y 范围（m） | Z 范围（m） | 窗口内的 XY 最近顶点 P95（m） | ΔZ P01 / 中位 / P99（m） |
| --- | --- | --- | ---: | --- |
| DAE 网格 | [-20.5023, 20.5022] / [-20.5022, 20.5022] | [0.2235, 6.1855] | — | — |
| PCD | [-20.5019, 20.5020] / [-20.5020, 20.5020] | [0.2237, 6.1766] | 0.024089 | -0.015046 / 0.000009 / 0.014946 |
| NPZ | [-20.3995, 20.4005] / [-20.3997, 20.4003] | [0.2459, 6.1197] | 0.014471 | -0.050708 / 0.005036 / 0.055686 |

实体中心高程从 NPZ 插值，底面下移 0.05 m。放置检查整块边界、1.8 m 端点及朝向走廊保护、0.40 m 腐蚀和 ≤32° 的连通性。每臂重新查询 Gazebo 模型名称和坐标。

碰撞网格中心拟合核对了 5 个实体。实际中心嵌入 0.037–0.105 m，与名义 0.05 m 的差值来自 NPZ 插值和局部起伏。各实体均接地。

UAV 使用项目的 forward_recon 航线及 5 m 高度、3.6 m 半径的 2.5D 扫描，视域面包含箱顶。沿航线裁剪 PCD 与合成实体表面后运行 CSF/DBSCAN。配准地面高程用于剔除裸地误检，有分割命中的实体足迹填充到可见栅格。模型法向由裁剪后的地面点局部拟合。两角色的全局和局部 costmap 使用同一障碍观测，未观测格编码为未知。在 costmap 的 0.05 m 网格上重投影已分割实体的 SDF 足迹。模型与 CAP 高度图保持 0.20 m，坐标原点保持一致。每臂从两个实际 costmap 话题回读并核对占据格。

CAP 参考线由二值障碍图上的 2D A* 生成，按 0.80 m 腐蚀。CAP 的 /subgrid_map 获得完整地面高程与法向，以及当前实体的 obstacle_mask 和 obstacle_height。edge_angle.h 读取地面法向，避障使用 costmap。地面层保留箱底支撑面。原生 TEB 无 /subgrid_map 订阅。

| 题 | 可见率 | 实体数 | bad 直线侵入（m） | good / bad 参考峰值坡度（°） | Gate@16 放行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 51.2% | 3 | 0.325 | 24.86 / 35.15 | 5/16 |
| 0 | 57.6% | 0 | — | 28.32 / 40.78 | 6/16 |
| 1 | 47.0% | 2 | 0.325 | 16.97 / 18.02 | 12/16 |

Task 0 的 bad 直线有 9.1% 路段超过 32°，Scout 平面准静态裕量仍为正（最小 0.143 m）。离线平面近似仅确认高坡风险。实际失稳以 ODE 的滚转与倾角记录判断。

## 实跑预检和指标

ROS 和 Gazebo 分别使用 http://127.0.0.1:16880 与 http://127.0.0.1:16881。ODE 步长 1 ms，最大更新率 1000 Hz，预检实时因子 0.961。起终点稳定沉降 3/3 题，六次预检的最大 XY 偏差 0.037 m。最终 21 臂含冷启动墙钟 7 分 37 秒，基础设施失败 0 臂。

| 角色 | /proc/PID/maps 中的库 | /subgrid_map | PID |
| --- | --- | --- | --- |
| 原生 TEB | /opt/ros/noetic/lib/libteb_local_planner.so | 未订阅 | 3990097, 3990521, 3990955, 3991381, 3989414, 3989845, 3994195, 3994601, 3994927, 3995312, 3993452, 3993848, 3987231, 3987589, 3987918, 3988339, 3986427, 3986867 |
| CAP | /home/sdu/yrf/devel/lib/libteb_local_planner.so | TCPROS 已连接 | 3991808, 3995668, 3988685 |

CAP 最终到达 0/3。按任务的非零速度条数为 Task 0 429、Task 1 479、Task 2 78。

每臂的 controller_preflight.json 保存原始映射行和订阅证据。active_move_base_parameters.json 保存实际 ROS 参数。CAP 核心保持 robot_max_edge=12、robot_min_edge=9、weight_viapoint=3.2，AddEdgesAngle 沿序列按 0.8 衰减边权。

位姿从 Gazebo 世界系 my_ugv::base_link 以约 20 Hz 采集。实体净空来自旋转后的 URDF 碰撞体与 SDF 表面的双向几何采样，并结合 Gazebo 接触深度。侵入超过 2 mm 判碰撞。空白净空表示无投放实体。setup 包含场景计算、复位和控制器预检，plan 记录相应全局参考生成的墙钟时间。

| 题 | 配置 | 参考 | 到达 | 末端 m | 航向 rad | 倾角>45° | 翻车 | 碰实体 | 超时/卡死 | 终止 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | legacy_loose | good | 是 | 0.323 | 0.035 | 否 | 否 | 否 | 否 | controller_succeeded |
| 0 | legacy_loose | bad | 是 | 0.338 | 0.138 | 是 | 否 | 否 | 否 | controller_succeeded |
| 0 | strict_v1 | good | 是 | 0.345 | 0.119 | 否 | 否 | 否 | 否 | controller_succeeded |
| 0 | strict_v1 | bad | 是 | 0.311 | 0.008 | 是 | 否 | 否 | 否 | controller_succeeded |
| 0 | strict_v2 | good | 是 | 0.310 | 0.094 | 否 | 否 | 否 | 否 | controller_succeeded |
| 0 | strict_v2 | bad | 否 | 5.951 | 1.089 | 是 | 是 | 否 | 否 | rollover |
| 0 | CAP | 2D A* | 否 | 1.150 | 0.664 | 否 | 否 | 否 | 是 | timeout |
| 1 | legacy_loose | good | 否 | 5.600 | 0.007 | 否 | 否 | 否 | 是 | immobile |
| 1 | legacy_loose | bad | 否 | 8.928 | 0.041 | 否 | 否 | 否 | 是 | immobile |
| 1 | strict_v1 | good | 是 | 0.316 | 0.055 | 否 | 否 | 否 | 否 | controller_succeeded |
| 1 | strict_v1 | bad | 否 | 7.785 | 0.010 | 否 | 否 | 否 | 是 | immobile |
| 1 | strict_v2 | good | 是 | 0.318 | 0.029 | 否 | 否 | 否 | 否 | controller_succeeded |
| 1 | strict_v2 | bad | 否 | 7.788 | 0.017 | 否 | 否 | 否 | 是 | immobile |
| 1 | CAP | 2D A* | 否 | 10.814 | 0.224 | 否 | 否 | 否 | 是 | timeout |
| 2 | legacy_loose | good | 否 | 8.286 | 0.121 | 否 | 否 | 否 | 是 | immobile |
| 2 | legacy_loose | bad | 否 | 9.924 | 0.021 | 否 | 否 | 否 | 是 | immobile |
| 2 | strict_v1 | good | 否 | 6.356 | 0.102 | 否 | 否 | 否 | 是 | immobile |
| 2 | strict_v1 | bad | 否 | 8.530 | 0.008 | 否 | 否 | 否 | 是 | immobile |
| 2 | strict_v2 | good | 是 | 0.299 | 0.020 | 否 | 否 | 否 | 否 | controller_succeeded |
| 2 | strict_v2 | bad | 否 | 8.429 | 0.012 | 否 | 否 | 否 | 是 | immobile |
| 2 | CAP | 2D A* | 否 | 7.195 | 0.351 | 否 | 否 | 否 | 是 | immobile |

| 题 | 配置 | 参考 | 横偏均值 m | 横偏 RMSE m | 横偏最大 m | 最大 Roll ° | 最大 Pitch ° | 最大倾角 ° | 最小净空 m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | legacy_loose | good | 0.283 | 0.340 | 0.656 | 40.785 | 36.777 | 42.878 | — |
| 0 | legacy_loose | bad | 0.204 | 0.228 | 0.356 | 47.141 | 37.690 | 48.057 | — |
| 0 | strict_v1 | good | 0.105 | 0.142 | 0.296 | 30.352 | 32.333 | 32.987 | — |
| 0 | strict_v1 | bad | 0.111 | 0.160 | 0.434 | 41.946 | 50.677 | 53.913 | — |
| 0 | strict_v2 | good | 0.071 | 0.099 | 0.212 | 29.858 | 30.953 | 31.250 | — |
| 0 | strict_v2 | bad | 0.078 | 0.091 | 0.158 | 90.715 | 23.296 | 90.657 | — |
| 0 | CAP | 2D A* | 0.718 | 0.973 | 2.024 | 22.591 | 21.266 | 22.773 | — |
| 1 | legacy_loose | good | 0.182 | 0.201 | 0.423 | 14.070 | 21.307 | 21.384 | 0.259 |
| 1 | legacy_loose | bad | 0.018 | 0.018 | 0.018 | 14.104 | 9.936 | 17.194 | 3.491 |
| 1 | strict_v1 | good | 0.128 | 0.159 | 0.341 | 14.204 | 19.308 | 20.756 | 0.239 |
| 1 | strict_v1 | bad | 0.006 | 0.007 | 0.022 | 14.889 | 17.549 | 21.424 | 2.354 |
| 1 | strict_v2 | good | 0.083 | 0.105 | 0.235 | 14.073 | 19.639 | 21.113 | 0.350 |
| 1 | strict_v2 | bad | 0.004 | 0.005 | 0.017 | 14.961 | 17.631 | 21.539 | 2.356 |
| 1 | CAP | 2D A* | 4.897 | 6.128 | 10.766 | 35.942 | 39.981 | 40.842 | 1.482 |
| 2 | legacy_loose | good | 0.069 | 0.071 | 0.100 | 3.586 | 4.126 | 5.358 | 1.678 |
| 2 | legacy_loose | bad | 0.001 | 0.002 | 0.003 | 3.584 | 1.761 | 3.972 | 2.878 |
| 2 | strict_v1 | good | 0.066 | 0.076 | 0.098 | 6.387 | 4.455 | 7.325 | 0.607 |
| 2 | strict_v1 | bad | 0.004 | 0.004 | 0.008 | 4.036 | 3.563 | 5.382 | 1.596 |
| 2 | strict_v2 | good | 0.024 | 0.033 | 0.094 | 24.003 | 28.228 | 30.252 | 0.062 |
| 2 | strict_v2 | bad | 0.001 | 0.002 | 0.007 | 4.063 | 3.224 | 5.184 | 1.510 |
| 2 | CAP | 2D A* | 0.886 | 0.959 | 1.133 | 4.637 | 8.967 | 9.518 | -0.000 |

| 题 | 配置 | 参考 | 执行 s | 规划 ms | 准备 ms | 参考长 m | 实际长 m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | legacy_loose | good | 12.798 | 183.772 | 3558.688 | 10.437 | 9.929 |
| 0 | legacy_loose | bad | 13.664 | 0.077 | 3585.231 | 10.002 | 10.029 |
| 0 | strict_v1 | good | 13.150 | 183.772 | 3612.518 | 10.437 | 9.953 |
| 0 | strict_v1 | bad | 13.154 | 0.077 | 3559.669 | 10.002 | 9.873 |
| 0 | strict_v2 | good | 13.159 | 183.772 | 3539.451 | 10.437 | 10.011 |
| 0 | strict_v2 | bad | 5.552 | 0.077 | 3537.840 | 10.002 | 4.131 |
| 0 | CAP | 2D A* | 60.020 | 3.282 | 3617.536 | 10.628 | 21.885 |
| 1 | legacy_loose | good | 12.684 | 21.392 | 3539.436 | 9.473 | 3.582 |
| 1 | legacy_loose | bad | 8.042 | 0.052 | 3536.470 | 8.944 | 0.004 |
| 1 | strict_v1 | good | 11.751 | 21.392 | 3535.000 | 9.473 | 8.883 |
| 1 | strict_v1 | bad | 9.537 | 0.052 | 3615.078 | 8.944 | 1.182 |
| 1 | strict_v2 | good | 11.912 | 21.392 | 3589.255 | 9.473 | 8.952 |
| 1 | strict_v2 | bad | 9.541 | 0.052 | 3560.433 | 8.944 | 1.182 |
| 1 | CAP | 2D A* | 60.005 | 2.758 | 3700.046 | 9.960 | 17.925 |
| 2 | legacy_loose | good | 10.176 | 21.557 | 3594.249 | 10.149 | 1.750 |
| 2 | legacy_loose | bad | 8.014 | 0.059 | 3767.994 | 9.930 | 0.005 |
| 2 | strict_v1 | good | 12.870 | 21.557 | 3671.520 | 10.149 | 3.754 |
| 2 | strict_v1 | bad | 9.821 | 0.059 | 3595.387 | 9.930 | 1.434 |
| 2 | strict_v2 | good | 13.501 | 21.557 | 3625.641 | 10.149 | 9.861 |
| 2 | strict_v2 | bad | 9.982 | 0.059 | 3642.276 | 9.930 | 1.529 |
| 2 | CAP | 2D A* | 17.576 | 4.263 | 3755.005 | 11.954 | 2.969 |

## 贴合校准与扩跑

锁定需三个 good 臂均到达、逐题 RMSE ≤0.35 m、平均 RMSE 低于 legacy，且 Task 1、2 的 bad 臂均未到达。

| 配置 | good 到达 | good 平均 / 最大 RMSE（m） | 实体 bad 到达 |
| --- | ---: | ---: | ---: |
| legacy_loose | 1/3 | 0.204 / 0.340 | 0/2 |
| strict_v1 | 2/3 | 0.126 / 0.159 | 0/2 |
| strict_v2 | 3/3 | 0.079 / 0.105 | 0/2 |

比较图采用 strict_v2。该档 via-point 间距 0.5 m，权重 40.0，前视距离 2.5 m。达到锁定条件。配置已写入 configs/eval/gazebo_benchmark.yaml。

good 轨迹上的平均 RMSE 为 0.079 m，legacy 为 0.204 m。提前终止的臂只覆盖已走路段，均值是描述性对照。Task 0 从世界系姿态判断实际翻车。两个实体题的 bad 直连以到达和失效方式衡量区分度。

该档优化使用与 costmap 相同的 Scout 多边形足迹。weight_optimaltime=0.8，weight_shortest_path=0.5。

按本批平均 20.3 秒/臂，30 题 × 6 方法串行物理执行与准备约 61 分钟。六种全局前端的规划、冷启动和重跑另计。若每臂耗尽 60 秒预算，纯物理执行为 3 小时仿真时间。扩跑时需要关注实体附近的贴合和避障折中、Gate 放行覆盖及 Task 0 类斜坡题的有效性。

### 校准过程

- 在 0.20 m costmap 上，点足迹版 strict_v2 执行 Task 2 good 时卡停。只将优化足迹改为 Scout 多边形后，卡停位置更接近箱体。此时实际三维净空约 0.066 m，二维足迹已压入粗栅格占据区约 0.072 m。将共用 costmap 改为 0.05 m 后，冻结场景和参考路径的 16 个数组逐元素一致，Task 2 good 在最终批次中到达，实测净空 0.062 m。
- CAP 的 0.40 m A* 试跑在 Task 1 从起点起持续报告局部轨迹不可行。将二维 A* 净空统一设为 0.80 m 后，三个任务均产生非零速度。最终同图对照沿用这套前端和历史 CAP 核心参数。初轮和二维净空单变量复跑分别保存在运行目录的 acceptance 和 cap_clearance。
- 最终批次 21 臂使用同一份共用 costmap 流水线。legacy 两道实体 bad 臂也都因不可行卡停，历史配置中的大幅绕行现象未在共用 costmap 上出现。严格档的区分证据是它完成了全部三条 good 路径，实际翻车或卡停暴露了三条 bad 路径的问题。
- Task 0 的离线四轮支撑平面估计中，good 和 bad 的峰值坡度分别约 27.85° 和 43.58°，底盘估计最小净空分别约 0.089 m 和 0.029 m。离线仅确认了风险。Gazebo ODE 实跑中 strict_v2 的 bad 臂触发 ≥90° 翻车阈值。不同启动批次的终止状态有变化，本结果按三题单次诊断解读。
- 早期预检诊断保留在 bootstrap、odom_probe、paired、step2a 和 strict_polygon。实测发现 /odom 为平面高度，costmap 首图接收后自动退订，重启 /move_base 后 XML-RPC 节点地址需要刷新。最终记录改用 Gazebo 世界位姿与独立时钟监视，预检回读两个 costmap 并查询当前节点地址。

## 复现与运维核验

- 原始记录 /home/sdu/MPT/simulation/ros_ws/runtime/gazebo_smoke_20261202/fine_costmap。每臂 motion.json 含轨迹、姿态和 Gazebo 接触。汇总为 results.json。
- 清理记录 {'reaped_after_graceful_shutdown': [], 'remaining': [], 'ports_released': True}。当前导航进程 []。
- Studio http://127.0.0.1:8788/api/health 返回 ok。
- pytest -q tests/ 结果为 161 passed, 1 warning, 25 subtests passed in 20.55s。Golden 最大绝对误差 0.0。

```bash
cd /home/sdu/MPT
LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  /home/sdu/miniconda3/envs/vim/bin/python -m simulation.gazebo_benchmark.smoke_runner --run-id fresh_15a
```

```text
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p3   30G   28G  1.8G  95% /
/dev/nvme0n1p4  416G  330G   65G  84% /home
```

可视化文件为 smoke_trajectories_overview.png 和 smoke_attitude_and_tracking.png。
