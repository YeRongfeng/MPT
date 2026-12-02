# 命名约定

- Python 模块、函数、参数、YAML 字段和 CLI 子命令使用能说明职责的小写名字。Python 和 YAML 用 `snake_case`，CLI 子命令和参数用连字符，Python 类用 `PascalCase`。
- 用信息来源和约束说明观测方案。当前配方使用 `domain: forest`、`observation: uav_survey` 和 `extra_obstacles`。
- `none` 保留基础地图障碍。 `safe_off_route` 在 Stage 1 保护示范轨迹。 `corridor_dynamic` 只用端点和地形，保护端点净空与宽缓坡连通走廊。
- 新代码和配置避免用 `v1`、`v2`、`v3`、`legacy`、`scout` 为当前机制命名。论文术语中的 Dual-Scale CSF-v2 指点云分割算法的冻结版本。
- 发布权重和只读数据缓存沿用原始文件名。旧 checkpoint 标记集中在 `training/checkpoints.py` 的只读映射，新 checkpoint 写入当前语义。论文术语历史对照见研究文档。[论文术语](research/METHOD_NOMENCLATURE.md)
