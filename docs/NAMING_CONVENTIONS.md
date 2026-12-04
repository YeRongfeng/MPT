# 命名约定

- Python 模块、函数、参数、YAML 字段和 CLI 子命令使用能说明职责的小写名字。Python 和 YAML 用 `snake_case`，CLI 子命令和参数用连字符，Python 类用 `PascalCase`。
- 用信息来源和约束说明观测方案。当前配方使用 `domain: forest`、`observation: uav_survey` 和 `extra_obstacles`。
- `none` 保留基础地图障碍。 `safe_off_route` 在 Stage 1 保护示范轨迹。 `corridor_dynamic` 只用端点和地形，保护端点净空与宽缓坡连通走廊。
- 路径和模型名描述用途。开发集用 `forest_dev`，封存集用 `forest_test_ca20`，训练里程碑用 `step_<更新数>.pth`。
- 磁盘元数据与读取器共用 `canonical_midpoint_frame`、`boundary_spline_bridge`、`heading_stability_rectangle` 和 `dual_scale_csf_dbscan`。每个环境的稳定图文件为 `stability_map.npz`。
- 报告注明数据划分、训练更新数和证据边界。原始时间戳和数值种子保留在记录字段。
