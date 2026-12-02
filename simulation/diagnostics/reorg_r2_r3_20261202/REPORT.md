# Task 14B 重构验收

验证环境为 Python 3.10.13、PyTorch 2.1.1+cu118、PyYAML 6.0.2 和 RTX 2060。重构前基线为 14A 提交 `49edd0a`，原始推理快照保存在 `tests/fixtures/reorg_golden_snapshot.npz`。

## 目录和代码量

| 项目 | 整理前 | 整理后 |
| --- | --- | --- |
| 根目录业务 Python | 24 个文件 | 0 个 |
| 旧目录 | `dit/`、`geometry/`、`tools/`、`diagnostics/`、`transformer/`、`scripts/` | 移入 `archive/pre_package_root/` |
| 历史测试 | 与主线测试混在 `tests/` | 49 个 Git 跟踪文件移入 `archive/legacy_tests/`，另保留一份旧二进制 fixture |
| 训练与推理入口 | 根目录脚本、旧包和部署脚本 | `python -m path_meanflow` 与语义化 YAML |
| 浏览器及数据工具 | `tools/visualizer/`、`tools/data/` | `apps/studio/`、`apps/data_tools/` |

整理后根目录非隐藏条目为 `AGENTS.md`、`README.md`、`pyproject.toml`、`requirements.txt`、`uv.lock`、`path_meanflow/`、`configs/`、`apps/`、`deployment/`、`simulation/`、`baselines/`、`docs/`、`tests/`、`data/`、`archive/`、`reference/` 和 `writing/`。依赖已归档接口的旧对照和仿真诊断也按原相对路径移入 `archive/pre_package_root/`。重新执行采用旧观测协议的对照时使用归档版本，现行基线入口记录 UAV 航线观测语义。

原五个大文件按 `wc -l` 合计 **20,659 行**。

| 原文件 | 行数 |
| --- | ---: |
| `grad_optimizer.py` | 6,220 |
| `posterior_pipeline.py` | 5,504 |
| `dataLoader_dit.py` | 3,452 |
| `dit/Models.py` | 4,429 |
| `uav_mask.py` | 1,054 |

新核心包同时包含从小模块和部署入口迁入的代码。以下是包内全部 Python 文件的行数。

| `path_meanflow/` 内的文件 | 行数 |
| --- | ---: |
| `__init__.py` | 1 |
| `__main__.py` | 7 |
| `cli.py` | 59 |
| `config.py` | 253 |
| `geometry/__init__.py` | 1 |
| `geometry/boundary_path.py` | 543 |
| `geometry/bspline.py` | 274 |
| `geometry/canonical.py` | 462 |
| `geometry/demo_fit.py` | 293 |
| `geometry/pointcloud_seg.py` | 178 |
| `geometry/poses.py` | 58 |
| `geometry/raster.py` | 55 |
| `geometry/target_fit.py` | 350 |
| `inference/__init__.py` | 1 |
| `inference/candidate_metrics.py` | 34 |
| `inference/planner.py` | 168 |
| `inference/visible_gate.py` | 128 |
| `models/__init__.py` | 1 |
| `models/layers.py` | 248 |
| `models/terrain_encoder.py` | 345 |
| `models/transformer.py` | 361 |
| `perception/__init__.py` | 1 |
| `perception/raster_inputs.py` | 65 |
| `perception/uav_survey.py` | 472 |
| `physics/__init__.py` | 1 |
| `physics/auditor.py` | 559 |
| `physics/derivatives.py` | 188 |
| `physics/mgda.py` | 277 |
| `physics/safety_cost.py` | 459 |
| `physics/sampling.py` | 534 |
| `physics/stability_map.py` | 163 |
| `training/__init__.py` | 1 |
| `training/checkpoints.py` | 81 |
| `training/config.py` | 123 |
| `training/dataset.py` | 204 |
| `training/stage1_flow.py` | 312 |
| `training/stage2_mgda.py` | 271 |
| `training/stage2_validation.py` | 258 |
| **合计** | **7789** |

最大文件为物理审计的 559 行。离线可编辑安装成功，`uv lock --check --offline` 通过。

## 数值与测试

- 原黄金快照覆盖静态扫图、动态障碍、完整观测和圆形障碍四个场景。其中两份发布权重每场景各生成 16 条候选。40 组浮点数组的最大绝对误差均为 **0**，选中索引、门控结果和输入掩码逐项相同。门槛为 `< 1e-5`。黄金 fixture 保留原样。
- 七份发布权重均以 `strict=True` 加载。用同一输入直接比较归档 Transformer 和新 Transformer，七份的所有参数键一致，前向最大绝对误差均为 **0**。
- Stage 2 新旧数据加载器在 8 组任务与 mask variant 的四通道输入、掩码、位姿和物理稳定性字段上完全一致。100 个固定验证索引与发布 checkpoint 完全一致。
- `python -m pytest -q tests/` 得到 **150 passed、25 subtests passed、0 failed**，耗时 20.64 秒。唯一警告来自已安装 Dash 的 pytest 插件。
- UAV 合成障碍检查覆盖整块拒采、1.8 m 端点净空、宽缓坡走廊及 Stage 1 专家净空。各 24 个固定种子下，Stage 1 和 Stage 2 的扫图加障碍平均耗时分别为 **7.97 ms** 和 **5.91 ms**，均低于 12 ms。测试在读取 `path_*.p` 时主动报错，Stage 2 的 train 和 val 端点任务均通过。

## YAML GPU 冒烟

| 阶段 | 覆盖 | 实测 |
| --- | --- | --- |
| Stage 1 | `--max-contexts 16 --epochs 1` | 尝试 16，准入 11，拒绝 5，完成 2 次 AdamW 更新。平均损失 1.125855，平均裁剪前梯度范数 7.766408。 |
| Stage 2 | `--max-updates 3` | 以发布的一阶段先验初始化，完成 3 次 MGDA + SGD 更新。裁剪前梯度范数分别为 0.528202、0.271825、0.366282。 |

两次运行的损失和梯度均有限。Stage 1 的单轮验证中，固定源的掩码失败为 14/16。Stage 2 保留 100 个任务 × 16 个源的验证规模，任务代价从 12.066621 到 12.044026。更新 3 的 strict 回归为 2/33（6.06%），曲率回归为 3/52（5.77%）。两项超过冻结的 5% 上限，`stage2_best.pth` 保留更新 0，更新 3 写入 `stage2_last.pth`。这些结果用于管线验收。临时训练目录已删除。

## 交叉仓库、打包和 Studio

- 在 ROS Noetic 及外部工作区环境中，真实 `terrain_dataset_generator.py` 通过 `py_compile` 和完整动态导入。其按需加载函数解析到已安装的 `path_meanflow.geometry.pointcloud_seg`。外部改动保留在外部工作区。
- 使用 `forest_stage2_main.pth` 实际导出 `.tar.gz`。解压到隔离目录，关闭 `PYTHONPATH` 和可编辑安装的初始化后，CPU 规划器生成 200 个有限航点，K=16。自动化测试同时覆盖增量地图接收器和部署输入。
- 已停止旧可视化进程。新 Studio 运行于 `0.0.0.0:8788`，默认预热 `forest_stage2_main.pth`。Python urllib 实测首页、`/api/health`、`/api/catalog`、`/api/scene`、`/api/generate` 均为 HTTP 200。目录有七个可读的 UTF-8 中文标签。动态扫图生成返回 16 条候选，本次门控选择索引 10 并拒绝放行。Chrome 实际点击生成，收到 16 条候选并显示选中轨迹。
- 开发基准 YAML 在同一验证任务上走通主模型和四份对照权重。论文术语文档经一次源码对照复核，保留验证门控和原研究协议的证据边界。
- 验收时唯一的 CUDA 计算进程为 Studio，显存约 522 MiB。根分区可用 1.8 GB，高于原运行脚本的 800 MiB 启动门槛，使用率仍为 95%。`/home` 可用 65 GB。
- 验证使用开发 `train` 和 `val`，受保护 final test 保持关闭。数据集、发布权重、ARIS 文件和黄金 fixture 保留原样。历史续训入口随旧代码归档，现行 checkpoint 迁移覆盖严格权重加载与元数据翻译。
