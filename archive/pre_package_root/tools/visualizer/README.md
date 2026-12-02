# Path MeanFlow Studio

在浏览器查看森林场景、编辑起终点与障碍，并用 RTX 2060 生成和诊断轨迹。前端是单文件 HTML，只请求本机服务。场景来自 pcseg 数据集的 `val` 和 `train`，各 100 张地图，每张 10 道数据集任务。

## 启动

在 `/home/sdu/MPT` 执行下面的命令。服务默认监听 `0.0.0.0:8788`，启动时预热冻结主模型。

```bash
tools/visualizer/start_server.sh start
tools/visualizer/start_server.sh status
tools/visualizer/start_server.sh restart
tools/visualizer/start_server.sh stop
```

在本机打开 [127.0.0.1:8788](http://127.0.0.1:8788/)，或从 Tailnet 打开 [100.113.166.115:8788](http://100.113.166.115:8788/)。`start` 和 `restart` 接受 `--host`、`--port`、`--device`。PID 和日志分别写到 `/home/sdu/tmp/mpt_visualizer.pid` 和 `/home/sdu/tmp/mpt_visualizer.log`。

## 使用

选场景后可载入任一数据集题、随机采样连通端点，或用 Shift＋左拖和右拖设起点与终点。按下的位置确定坐标，拖拽方向确定车头角。生成前可选观测模式、手绘障碍和盲区、调整 K 和噪声。点击「生成轨迹」或按 Space / Enter。点击候选线或列表切换诊断，点击违规卡可定位区间，移动到任一剖面图可按弧长同步查看车体。

| 模型 | 权重 |
| --- | --- |
| **pcseg + UAV-v3 Stage 2，u=11,700** | `path_meanflow_forest_yaw_v5_pcseg_uav_v3_s2_20261201/stage2_peak_strict.pth` |
| pcseg + UAV-v3 Stage 2，u=12,500 | `path_meanflow_forest_yaw_v5_pcseg_uav_v3_s2_20261201/stage2_update_012500.pth` |
| pcseg + UAV-v3 Stage 2，u=9,100 | `path_meanflow_forest_yaw_v5_pcseg_uav_v3_s2_20261201/stage2_best.pth` |
| pcseg + UAV-v3 Stage 1，ep20 | `path_meanflow_forest_yaw_v5_pcseg_uav_v3_s1_20261201/stage1_epoch_020.pth` |
| Clean Stage 2，UAV-v1，u=7,200 | `path_meanflow_forest_yaw_v5_clean_s2_20261130/stage2_best.pth` |

## 诊断口径

Visible Gate 使用候选的可见法向、输入 Mask 和解析曲率。Gate 拒放时，仍显示正式选路逻辑返回的候选，供检查失败原因。全知物理审计调用 `trajectory_validity_metrics`，结合 Task 11B 的连续路径栅格穿越检查。稳定裕量插值使用 yaw-v5 的世界坐标缓存。碰撞检查沿用 0.2 m 半径膨胀，0.6 × 0.4 m 矩形用于显示车体姿态。1,001 个解析曲率值投影到 200 个航点，每个区间保留最大绝对值。诊断卡按碰撞、侧翻、盲区或越界、曲率排序，并同时列出重叠原因。

`/api/generate` 返回世界网格投影 `effective_input_mask` 和实际送入模型的 120×120 任务坐标栅格 `canonical_input_mask`。浏览器底图使用世界网格投影。要复现原生 UAV 扫描，两次调用使用相同端点、`mode`、`mask_seed` 和手绘图层。若直接传入 `uav_observation`，服务按自定义世界栅格处理。A/B 共用题目、观测与源噪声。

## 验收

- 5 个新增 pytest 用例通过。与 `protocol.score` 和 Task 11B 存档比对了 `val/env000000` 第 0 题的静态及动态 UAV 结果。Gate 选中索引与联合判定一致，峰值曲率与最小稳定裕量的误差小于 `1e-4`。
- Chromium 在 1280×720 和 1920×1080 下通过交互检查，页面请求均来自本机服务。
- 五个注册模型均在 RTX 2060 上完成 K=1 试跑。
- 本机首页、Tailscale 健康接口和生成接口实测均返回 200。单模型 K=16 的一次完整 HTTP 请求约 220 ms。双模型 K=32 的一次完整请求约 714 ms，含逐点审计和回包，两次模型推理分别约 28 ms 和 23 ms。双模型常驻时进程显存约 756 MiB。
- 既有测试 443 项通过，另有 7 项失败。禁止导入 Studio 后单跑这 7 项，全部复现。原因为旧参数或样本断言、Neural A* 依赖或缓存兼容性，以及缺失的 Scout YAML。
