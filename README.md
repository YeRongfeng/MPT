# Boundary-Constrained Path MeanFlow

固定窗口的粗糙地形全局路径规划。模型读入局部地形、可通行掩码和起终位姿，生成满足一阶边界约束的 B 样条路径。森林发布权重使用 20 m 物理地图和 24 m 任务规范栅格。

## 安装

使用已配置 PyTorch 的 Python 3.10 环境。在仓库根目录运行以下命令。项目机器的参考环境为 PyTorch 2.1.1、CUDA 11.8 和 PyYAML 6.0.2。

```bash
source /home/sdu/miniconda3/bin/activate vim
export TMPDIR=/home/sdu/tmp MPLCONFIGDIR=/home/sdu/tmp/matplotlib LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib
pip install --no-deps --no-build-isolation -e .
```

`requirements.txt` 记录参考 Conda 环境。实车解压包使用单独的 Python 依赖清单。[实车部署](deployment/README.md)

## 常用命令

| 操作 | 从仓库根目录执行 |
| --- | --- |
| 启动常驻 Studio | `apps/studio/start_server.sh start` |
| 前台运行 Studio | `python -m path_meanflow studio --port 8788` |
| Stage 1 预训练 | `python -m path_meanflow train-stage1 --config configs/train/stage1_forest.yaml` |
| Stage 2 精调 | `python -m path_meanflow train-stage2 --config configs/train/stage2_forest_mgda.yaml` |
| 森林开发验证 | `python -m apps.studio.benchmark --config configs/eval/forest_benchmark.yaml` |
| 导出离线实车包 | `python -m path_meanflow export-bundle --checkpoint data/releases/forest_stage2_main.pth --output deployment/bundles/forest --archive` |
| 运行回归测试 | `python -m pytest -q tests/` |

Studio 默认监听 `0.0.0.0:8788`，预热 `forest_stage2_main.pth`。浏览器里可以调整起终点、航线观测和障碍，查看候选轨迹与逐点物理诊断。[打开本机 Studio](http://127.0.0.1:8788/) · [Studio 使用说明](apps/studio/README.md)

训练配置默认使用 CUDA，训练输出放在 `runs/`。Stage 2 默认以发布的一阶段先验初始化，用 `--prior-checkpoint runs/forest_stage1/stage1_best.pth` 可衔接刚完成的 Stage 1。YAML 内的数据路径和权重路径相对于运行目录，`dataset_config` 相对于训练 YAML。开发集位于 `data/datasets/forest_dev`，示范拟合默认使用 `data/cache/target_cache`。CA20 只读测试集单独封存于 `data/datasets/forest_test_ca20`。[数据集清单](data/datasets/MANIFEST.json) · [权重清单](data/releases/MANIFEST.json)

## 目录

| 路径 | 内容 |
| --- | --- |
| `path_meanflow/` | 地形输入、B 样条、Transformer、物理审计、训练和推理 |
| `configs/` | 数据、两阶段训练和开发验证配方 |
| `apps/studio/`、`apps/data_tools/` | 可视化、开发基准和数据整理命令 |
| `deployment/` | ROS 接口、增量地图、离线预测和实车打包 |
| `baselines/`、`simulation/` | 对照规划器、仿真和诊断记录 |
| `tests/` | 黄金推理、训练、数据、物理、部署和 Studio 回归 |
| `simulation/benchmarks/` | 开发验证、CA20 冻结评测与 Gazebo 诊断报告 |

[架构与数据流](docs/ARCHITECTURE.md) · [命名约定](docs/NAMING_CONVENTIONS.md) · [论文术语和证据边界](docs/research/METHOD_NOMENCLATURE.md)
