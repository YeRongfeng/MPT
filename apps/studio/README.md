# Path MeanFlow Studio

在浏览器查看森林场景、编辑起终点与障碍，并用 RTX 2060 生成和诊断轨迹。前端是单文件 HTML，只请求本机服务。场景来自 pcseg 数据集的 `val` 和 `train`，各 100 张地图，每张 10 道数据集任务。

## 启动

在 `/home/sdu/MPT` 执行下面的命令。服务默认监听 `0.0.0.0:8788`，启动时预热冻结主模型。

```bash
apps/studio/start_server.sh start
apps/studio/start_server.sh status
apps/studio/start_server.sh restart
apps/studio/start_server.sh stop
```

在本机打开 [127.0.0.1:8788](http://127.0.0.1:8788/)，或从 Tailnet 打开 [100.113.166.115:8788](http://100.113.166.115:8788/)。`start` 和 `restart` 接受 `--host`、`--port`、`--device`。PID 和日志分别写到 `/home/sdu/tmp/mpt_studio.pid` 和 `/home/sdu/tmp/mpt_studio.log`。

## 使用

选场景后可载入任一数据集题、随机采样连通端点，或用 Shift＋左拖和右拖设起点与终点。按下的位置确定坐标，拖拽方向确定车头角。生成前可选观测模式、手绘障碍和盲区、调整 K 和噪声。点击「生成轨迹」或按 Space / Enter。点击候选线或列表切换诊断，点击违规卡可定位区间，移动到任一剖面图可按弧长同步查看车体。

模型目录读取 `data/releases/` 内的七份发布权重，默认二阶段主模型是
`forest_stage2_main.pth`。对照列表还包括均衡模型、严格曲率模型、一阶段先验和三份基线。
本机的 `runs/` 权重存在时，也可选「推荐新版：Hybrid 反事实+曲率裕度 15000 updates」和
「消融对照：仅曲率裕度 12500 updates」。Studio 直接读取这两份权重用于推理。

## 诊断口径

Visible Gate 使用候选的可见法向、输入 Mask 和解析曲率。Gate 拒放时，仍显示正式选路逻辑返回的候选，供检查失败原因。全知物理审计调用 `trajectory_validity_metrics`，结合 Task 11B 的连续路径栅格穿越检查。稳定裕量插值使用 航向稳定性 的世界坐标缓存。碰撞检查沿用 0.2 m 半径膨胀，0.6 × 0.4 m 矩形用于显示车体姿态。1,001 个解析曲率值投影到 200 个航点，每个区间保留最大绝对值。诊断卡按碰撞、侧翻、盲区或越界、曲率排序，并同时列出重叠原因。

`/api/generate` 返回世界网格投影 `effective_input_mask` 和实际送入模型的 120×120 任务坐标栅格 `canonical_input_mask`。浏览器底图使用世界网格投影。要复现原生 UAV 扫描，两次调用使用相同端点、`mode`、`mask_seed` 和手绘图层。若直接传入 `uav_observation`，服务按自定义世界栅格处理。A/B 共用题目、观测与源噪声。
