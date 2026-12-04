# 项目架构

`path_meanflow` 是计算核心。CLI、Studio 和 ROS 从各自的入口调用核心包。物理地图配置包括 20 m × 20 m、100 × 100 栅格。模型使用 24 m × 24 m、120 × 120 的任务栅格。两者的像素分辨率都是 0.2 m。

```mermaid
flowchart TD
    cli["统一 CLI"] --> train["Stage 1 / Stage 2"]
    cli --> studio["Studio"]
    ros["ROS / 离线预测"] --> planner["常驻规划器"]
    studio --> gate["可见门控"]
    studio --> audit["全知物理审计"]
    planner --> gate
    planner --> weights["checkpoint 读写"]
    train --> weights
    train --> dataset["森林任务数据集"]
    train --> cost["可微 F/S/K 代价与 MGDA"]
    train --> audit
    dataset --> survey["UAV 航线与输入掩码"]
    dataset --> fit["示范拟合"]
    survey --> geom["地图与路径几何"]
    fit --> sampling["物理栅格采样"]
    cost --> sampling
    audit --> sampling
    gate --> model["PathMeanFlowTransformer"]
    weights --> model
    model --> geom
    geom --> cfg["地图与车辆配置"]
    sampling --> cfg
```

## 数据流

1. **地图。** 数据工具将点云障碍分割写入派生地图，保留高程和地面法向。训练读取 `data/datasets/forest_dev` 与各环境的 `stability_map.npz`。CA20 封存集由独立评测入口读取。
2. **观测。** 起终点连线建立任务规范坐标系。扫图从航线执行 2.5D 通视检查，合并可见障碍并按车辆半径腐蚀。模型输入为三通道法向和一个可通行掩码。遮挡区的法向用有固定种子的高斯噪声填充。
3. **Stage 1。** 将示范拟合成满足边界、曲率与稳定裕量要求的 44 维自由路径坐标。训练批次记录拟合准入和拒绝原因。验证使用端点生成的观测，按冻结源噪声统计单步路径的掩码失败率。
4. **Stage 2。** 从一阶段权重初始化，端点任务来自地图内的清单。生成 $t=1,r=0$ 的候选，解析解码位置、航向、曲率。可微禁区、稳定性、曲率三项梯度分别归一化，经 MGDA 合并后用 SGD 更新。验证将同任务、同源候选与更新前的先验配对，以回归上限约束最佳模型选择。
5. **推理。** 单次模型映射输出 22 × 2 自由路径坐标。B 样条解析解码给出 200 个航点。多候选路径用 598 个点排查掩码违规，并用可见法向与 1,001 点解析曲率排序。物理地图的航向稳定性字段用于验证或 Studio 审计。

## 接口边界

- `training/checkpoints.py` 按唯一的磁盘元数据契约严格加载模型。发布清单记录本地权重与 SHA256。
- `physics/auditor.py` 为训练验证、离线评分和 Studio 提供硬判定。Studio 的逐段标注调用共享栅格遍历，并展示点云障碍和手绘障碍的单项原因。
- `deployment/export_bundle.py` 将推理源码、纯模型权重、ROS 包和输入协议写入独立目录，`--archive` 额外生成可解压的压缩包。实车按部署依赖表准备 Python 环境。
