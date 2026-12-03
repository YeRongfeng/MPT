# Uneven Planner

## 比较角色

Uneven Planner 是崎岖地形上的起终点搜索与轨迹优化方法。完整点云配置必须标成
**Privileged**；部分点云配置使用与本文方法相同的冻结 UAV observation mask。
两者是同一方法的输入配置，不是两个方法名。

## 复现边界

实现来自上游 ROS `KinoAstar + ALMTrajOpt` 链路，源码副本位于
`baselines/third_party/uneven_planner_original`，一次性入口位于
`uneven_baseline_cli`。它在同一张 20 m 地图和同一组 start/goal pose 上重新求解，
输出转换为统一评价器使用的二维路径；外部参考工作区不参与构建或写入。

MPT 的 `0.2 m` 高程栅格先双线性采样为 `0.05 m` XYZ PCD。partial 配置只保留
插值支持完全位于冻结 mask 内的点，并把无点支持区域标为不可通行；随后仍由
`UnevenMap` 完成邻域拟合和 `SE(2)` 地形构图。

```bash
scripts/run_uneven_frozen_validation.sh partial
scripts/run_uneven_frozen_validation.sh full
```

## 计时边界

`planning_time_s` 仅包含 Kino A*、初值构造和 ALM 优化。
`end_to_end_time_s` 还包含 PCD 准备、ROS 启动、地图构建或载入以及输出解析。
统一 hard checker 位于两者之外。Found=false 的快速起点拒绝会单独影响全部任务平均，
因此报告中还提供只对 Found=true 样本统计的规划时间。

## 20 m PCSEG 森林适配

`uneven_planner` 支持 `static_partial` 和 `dynamic_partial`。
`uneven_planner_full` 使用 `full_observation` 提供完整信息参考。
三种模式共用配置空间掩码，采样 PCD 时在未知、不可用和可见障碍位置省略点。
原生 `UnevenMap` 把离最近点超过 0.036 m 的单元写入不可通行层。
PCD 的水平间距为 0.05 m。可见表面的高程沿用物理坐标。

在已按 MPT 配置好 `baselines/uneven_planner_ws` 的机器上，从仓库根目录更新一次原生构建。
补丁扩展 PCSEG 模式的 PCD 高程裁剪范围，旧入口沿用原有高程区间。

```bash
git apply baselines/uneven_ros/observed_height_range.patch
source /opt/ros/noetic/setup.bash
(cd baselines/uneven_planner_ws && catkin_make --pkg uneven_map uneven_baseline_cli -j2)
```

`setup_time_ms` 包含 PCD 生成、写入及原生 `map_setup_s`。
`query_time_ms` 使用原生 `planner_compute_s`，分别保存进程墙钟时间和 1,001 点解析曲率。

## 2026-08-29 输入链路审计

旧适配器预先创建了零字节 `.map` 文件，而上游只检查文件能否打开，导致跳过 PCD
地形构建并使用默认平坦 map buffer。旧文件
`uneven_current_frozen_validation.json` 中的 Found `100%`、Feasible@1 `40.0%`
以及 `2.6291 s` 因而全部作废，不再进入方法比较。

修正后，完整点云 smoke 的地图预处理为 `92.06 s`，单地图文本缓存约 `464 MB`；
partial point-cloud smoke 在 `dataset1_env000005/path_0` 上 Found 和 Feasible@1
均为 true，纯规划 `0.293 s`、地图预处理 `51.33 s`、端到端 `53.43 s`。
该条只验证接口，不作为全量结果。

partial point-cloud 的冻结 60 环境/800 任务 validation 已按 8 个确定性 shard 启动。
任务键、mask、stability map 和 hard checker 与 Boundary-Constrained Path MeanFlow、
Neural A* 相同；结果仍属于 validation，不访问 final test。
