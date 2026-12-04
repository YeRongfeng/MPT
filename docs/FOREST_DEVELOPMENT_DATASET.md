# 森林开发数据集

开发集位于 `data/datasets/forest_dev`。训练和验证各使用 100 个环境，分别有 10,000 和 1,000 条示范路径。地图保留高程、法向、有效范围和点云障碍掩码。每个环境的 `stability_map.npz` 绑定同目录 `map.p` 的 SHA256。

Stage 1 读入示范，按固定拟合规则使用 `data/cache/target_cache/train` 中的拟合缓存。Stage 2 读入固定开发任务及其端点。训练配置均使用 [forest_pcseg.yaml](../configs/dataset/forest_pcseg.yaml)。

CA20 测试集独立封存于 `data/datasets/forest_test_ca20`，仅用于最终冻结评测。[数据集清单](../data/datasets/MANIFEST.json) · [研究协议](research/STAGE2_RESEARCH_PROTOCOL.md)
