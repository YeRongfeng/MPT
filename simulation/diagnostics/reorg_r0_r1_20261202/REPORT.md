# Task 14A · Phase R0 / R1 整理战报

整理前代码冻结于本地提交 `1d0b99b`，标签为 `archive/pre-reorg-20261202`。根目录文件由 **96 降至 34**，目录由 **32 降至 23**。已归档 **195 个条目**，永久清理 **8 个授权路径**。删除窗口内 `/home` 新增 **12,256,448,512 B（12.26 GB，11.41 GiB）** 可用空间。

Phase R1 保留了仍在使用的路径。工作区内实际盘点到 30 张根目录 `figure_*.png` 和 45 个日期命名的 shell 脚本。保护范围包含两版森林、共享缓存及七组冻结源权重。黄金推理与五场景补测仅访问 `val`，未访问 protected final。未推送 Git。

## R0 黄金快照与回归

`tests/fixtures/reorg_golden_snapshot.npz` 在归档前通过 Visualizer 的真实推理入口生成，大小 **224,745 B**。两个模型分别覆盖 val 的 4 个冻结题，每题共享 16 个候选源。固定 `source_seed=20260831`、`mask_seed=20260821`，Visible Gate 使用 598 个遮罩采样点和 1,001 个曲率采样点，放行阈值为 1.6 m⁻¹。CPU 单线程生成和复跑，避开不同设备之间的浮点差异。

| val 环境／第 0 题 | 观测 | 分支 |
| --- | --- | --- |
| `env000000` | `uav_v3_static` | v3b u10000、Clean S2 u7200 |
| `env000000` | `uav_v3_dynamic` | v3b u10000、Clean S2 u7200 |
| `env000002` | `full` | v3b u10000、Clean S2 u7200 |
| `env000056` | `full` 加半径 0.50 m 圆障碍，圆心为原始专家路径中点（−0.05858128, 3.42411947）m | v3b u10000、Clean S2 u7200 |

快照保存请求、选中索引、放行位、世界坐标 `(200, 3)`、解析峰值曲率、离线物理稳定余量、Gate 可见稳定余量、`(16, 200, 2)` 候选以及 canonical 输入掩码。实际复跑的最大绝对误差为 **0**，离散结果逐元素相同。

归档前六组测试 **63 passed**。删除完成后按任务要求运行七组测试，包含新增黄金回归。

```text
67 passed, 1 warning in 112.40s (0:01:52)
```

剩余警告来自已安装的 Dash pytest 插件。默认 pytest 收集限定在 `tests/`，并忽略本机 `archive/`，防止历史快照和第三方测试混入。正式测试目录成功收集 468 项，本次运行覆盖指定的七组。

## R1 根目录留存清单

统计根目录第一层，含隐藏文件和目录。现有目录包括 `.Trash-0`、`.agents`、`.aris`、`.git`、`.pytest_cache`、`.venv`、`.vscode`、`__pycache__`、`archive`、`baselines`、`data`、`deployment`、`diagnostics`、`dit`、`docs`、`geometry`、`reference`、`scripts`、`simulation`、`tests`、`tools`、`transformer`、`writing`。

| 文件 | 留存原因 |
| --- | --- |
| `.codex` | 仓库跟踪的 Codex 标记。 |
| `.codex-chat-rpc.jsonl` | 本机被忽略的 Codex 会话日志。 |
| `.gitignore` | 本机产物与允许入库的黄金夹具规则。 |
| `.python-version` | Python 版本选取。 |
| `AGENTS.md` | 项目规则与 ARIS 工作边界。 |
| `ESDF3d_atpoint.py` | `grad_optimizer.py` 的延迟导入。待 Task 14B 解耦后归档。 |
| `MANIFEST.md` | 项目目录索引。 |
| `README.md` | 项目使用入口与归档说明。 |
| `audit_direct_cost_mgda_geometry.py` | `tests/test_direct_cost_mgda_geometry.py` 导入。 |
| `audit_distribution_constrained_stage2.py` | `tests/test_distribution_constrained_stage2_audit.py` 导入。 |
| `boundary_constrained_path.py` | 主线轨迹边界约束与路径表示。 |
| `bspline_utils.py` | 主线 B 样条基和导数。 |
| `dataLoader_dit.py` | 主线地形和轨迹加载。 |
| `evaluate_stage2_dev_selection.py` | `diagnostics/q1_evaluate.py` 导入。 |
| `evaluator.py` | `grad_optimizer.py` 顶层导入。待 Task 14B 解耦后归档。 |
| `experiment_direct_cost_mgda_vs_fixed_sgd.py` | `tests/test_direct_cost_mgda_vs_fixed_sgd.py` 导入。 |
| `grad_optimizer.py` | 主线轨迹约束代价与离线裁判。 |
| `map_config.py` | 共享栅格、数据路径和物理阈值。 |
| `mgda_utils.py` | 主线多梯度组合。 |
| `path_inputs.py` | 训练和推理共享的掩码与法向输入。 |
| `posterior_pipeline.py` | 主线训练、推理和验证流程。 |
| `pyproject.toml` | 依赖配置和 pytest 默认收集范围。 |
| `relative_motion_utils.py` | `dataLoader_dit.py` 顶层导入。待 Task 14B 解耦后归档。 |
| `requirements.txt` | 环境依赖清单。 |
| `stage1_diagnostics.py` | 主线 Stage 1 诊断函数。 |
| `stage2_critic.py` | `tests/test_stage2_source_transport.py` 导入。 |
| `stage2_pmta_training.py` | `posterior_pipeline.py` 的延迟导入及 PMTA 测试。待 Task 14B 解耦后归档。 |
| `stage2_source_transport_training.py` | `tests/test_stage2_source_transport.py` 导入。 |
| `train_compact_stage1.py` | 路径、任务编码和记忆相关四组现有测试导入。 |
| `train_flow.py` | 主线训练 CLI。 |
| `uav_mask.py` | 主线 UAV 观测和障碍遮罩。 |
| `utils.py` | `dataLoader_dit.py` 顶层导入。待 Task 14B 解耦后归档。 |
| `uv.lock` | 已锁定的依赖版本。 |
| `visualize_uav_observation.py` | `tests/test_uav_observation.py` 导入。待 Task 14B 解耦后归档。 |

## 分组归档

归档使用同一文件系统内的路径迁移。文件和目录计数包含子树，符号链接按文件条目计。

| `archive/` 子目录 | 第一层迁移条目 | 文件或符号链接总数 | 目录总数 | 迁移内容 |
| --- | ---: | ---: | ---: | --- |
| `legacy_diagnostics` | 82 | 3,590 | 596 | 10 个散落日志和其余历史诊断目录 |
| `legacy_dirs` | 5 | 583 | 250 | `legacy/`、`predictions/`、`evaluation_results/`、`visualization/`、`terrain/`。根目录 `diagnostics/` 仍由现存模拟与分析脚本引用。 |
| `legacy_figures` | 32 | 74 | 4 | 30 张 `figure_*.png`、`initial_trajectories_visualization.png` 和 `figures/` |
| `legacy_root_scripts` | 31 | 31 | 0 | 未被留存代码或测试导入的 31 个根目录脚本 |
| `legacy_scripts` | 37 | 37 | 0 | 37 个日期命名的 shell 脚本 |
| `legacy_small_data` | 4 | 1,805 | 67 | `stage1_uav_mask_continuous{,_v2,_v3}` 和 `terrain` |
| `third_party_unused` | 4 | 115 | 37 | `causal-conv1d-1.1.3/`、`mamba-1.1.1/`、`vim/`、`vision_mamba/`。根目录 `transformer/` 被 DiT 导入，并由部署打包清单复制。 |

归档保持原文件名。对应旧路径分别为仓库根目录、`scripts/`、`simulation/diagnostics/` 与 `data/`。被 Git 跟踪的旧内容可通过整理前标签查阅。旧脚本里的历史相对路径按旧布局编写，回溯时应在对应旧位置恢复执行所需文件。

以下日期脚本仍有调用方或来源清单，留在 `scripts/`。

| 脚本 | 引用示例 |
| --- | --- |
| `forest_hab_teb20_environment_20261102.sh` | `simulation/run_efficiency_pilot_20261103.py:63`；`simulation/run_teb100_20261103.py:125` |
| `hab_calibration_environment_20261029.sh` | `scripts/run_hab_axis_cap_20261030.sh:5`；`scripts/run_hab_axis_cap_20261030.sh:18` |
| `run_forest_stage2_20261021.sh` | `simulation/check_forest_stage2.py:27` |
| `run_forest_stage2_hab_20261102.sh` | `data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/RUN_MANIFEST.json:41` |
| `run_hab_axis_cap_20261030.sh` | `simulation/validate_hab_axis_cap_20261030.py:61` |
| `run_hab_expanded_selection_20261030.sh` | `simulation/verify_hab_latest_20261030.py:148` |
| `run_hab_latest_confirmation_20261030.sh` | `simulation/verify_hab_latest_20261030.py:155` |
| `run_hab_theory_repeat36_20261030.sh` | `simulation/validate_hab_axis_cap_20261030.py:58` |

指定的 9 份近期里程碑均留在 `simulation/diagnostics/`。额外保留以下 53 个历史入口，以维持现存脚本、测试、固定评测或来源清单依赖。

| 目录 | 引用示例 |
| --- | --- |
| `forest_constrained_fit_20261022` | `simulation/build_forest_fit_comparison.py:52` |
| `forest_hab_15_9_9p1_20261031` | `data/forest_hab_15_9_9p1_yaw_v5_20261104/GENERATION_CONFIG.json:37`；`data/forest_hab_15_9_9p1_yaw_v5_20261104/GENERATION_CONFIG.json:40` |
| `forest_hab_15_9_9p1_offline_20261102` | `simulation/evaluate_stage1_yaw_rules_20261106.py:18` |
| `forest_map_stage2_offline_20261028` | `baselines/evaluate_current_forest.py:18` |
| `forest_overfit_curvature_analysis_20261023` | `simulation/summarize_forest_curvature_distribution.py:79` |
| `forest_stage1_generation_comparison_20261023_v2` | `simulation/summarize_forest_curvature_distribution.py:14` |
| `forest_stage1_generation_diagnosis_20261023` | `simulation/run_forest_stage1_overfit.py:77` |
| `forest_stage1_overfit_20261023` | `simulation/analyze_forest_overfit_curvature.py:15`；`simulation/audit_meanflow_training_mechanism.py:137` |
| `forest_stage2_20261021` | `simulation/check_forest_stage2.py:22` |
| `forest_training_20261021` | `simulation/check_forest_training.py:16` |
| `forest_yaw_v5_cache_20261105` | `data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/RUN_MANIFEST.json:36`；`simulation/preflight_forest_yaw_v5_stage1_20261105.py:23` |
| `forest_yaw_v5_generation_20261104` | `tools/data/run_forest_yaw_v5_20261104.py:10` |
| `hab_expanded_selection_20261030` | `simulation/expand_hab_selection_20261030.py:15`；`simulation/optimize_hab_with_motion_20261030.py:20` |
| `hab_explicit_slip_20261030` | `simulation/hab_explicit_slip_20261030.py:18` |
| `hab_latest_confirmation_20261030` | `simulation/verify_hab_latest_20261030.py:152`；`simulation/verify_hab_latest_20261030.py:17` |
| `hab_motion_optimization_20261030` | `simulation/optimize_hab_with_motion_20261030.py:18` |
| `hab_neighborhood_search_20261030` | `simulation/search_hab_neighborhood_20261030.py:12` |
| `hab_operational_calibration_20261029` | `simulation/hab_operational_calibration_20261029.py:17`；`simulation/preflight_hab_validation_20261029.py:15` |
| `hab_parameter_optimization_20261030` | `simulation/optimize_hab_parameters_20261030.py:15` |
| `hab_slip_risk_optimization_20261031` | `simulation/optimize_hab_slip_risk_20261031.py:20` |
| `hab_theory_20261029` | `simulation/derive_hab_theory_20261029.py:21`；`simulation/hab_explicit_slip_20261030.py:38` |
| `hab_theory_validation_20261030` | `simulation/expand_hab_selection_20261030.py:16`；`simulation/optimize_hab_parameters_20261030.py:16` |
| `mgda_cross_batch_20261107` | `simulation/diagnose_mgda_cross_batch_20261107.py:13`；`simulation/diagnose_mgda_pooled_gradient_20261107.py:13` |
| `neural_vs_pmf_yaw_v5_20261124` | `baselines/audit_neural_heading_20261124.py:32`；`simulation/audit_live_slope_mask.py:19` |
| `paired_old20_failure_analysis_20261029` | `simulation/analyze_paired_old20_paths_20261029.py:12` |
| `scout_contract_20261019` | `geometry/scout_generation.py:63` |
| `scout_endpoint_field_trace_20261020_v2` | `simulation/verify_goal_yaw_fix.py:13`；`tests/test_goal_yaw_initialization.py:11` |
| `scout_endpoint_precheck_20261020` | `simulation/analyze_endpoint_precheck.py:9` |
| `scout_generation_integration_20261019` | `simulation/run_scout_frontend_probe.py:17`；`simulation/run_scout_real_generation_pilot.py:26` |
| `scout_goal_yaw_fix_20261020` | `simulation/verify_goal_yaw_fix.py:12` |
| `scout_hab_only_generation_20261020` | `simulation/run_endpoint_precheck_pilot.py:13`；`simulation/run_overlap_fixed_requests.py:14` |
| `scout_optimizer_delta_probe_20261020` | `simulation/analyze_optimizer_trace.py:15` |
| `scout_optimizer_trace_20261020_v2` | `simulation/analyze_optimizer_trace.py:13` |
| `scout_overlap_fix_20261020` | `simulation/analyze_endpoint_precheck.py:10`；`simulation/analyze_optimizer_trace.py:14` |
| `scout_parameters_20261016` | `simulation/hab_boundary_validation_20261029.py:14`；`simulation/hab_operational_calibration_20261029.py:69` |
| `scout_restored_generation_20261020_v2` | `simulation/run_scout_sim_dataset_pilot.py:22`；`simulation/run_scout_sim_raw_pilot.py:22` |
| `scout_sim_raw_generation_20261020_v2` | `simulation/run_hab_only_generation_pilot.py:19`；`simulation/run_scout_failure_trace.py:18` |
| `scout_support_calibration_20261019` | `simulation/scout_support_refinement.py:154` |
| `stage1_best_cross_yaw_20261106` | `simulation/evaluate_stage1_yaw_rules_20261106.py:19` |
| `stage1_bn_training_comparison_20261026` | `simulation/check_endpoint_dropout_gradients.py:24`；`simulation/check_stage1_initial_map_route.py:80` |
| `stage1_loss_directions_20261026` | `simulation/check_endpoint_dropout_gradients.py:22` |
| `stage1_terrain_imitation_20261125` | `simulation/diagnostics/step2_surgical_ablation_20261130/evaluate_step2_stage1.py:26` |
| `stage2_best_cross_yaw_20261107` | `simulation/evaluate_stage2_yaw_rules_20261107.py:9` |
| `stage2_validation_margin_20261107` | `simulation/audit_stage2_validation_margin_20261107.py:18` |
| `stage2_yaw_cap20_20261107` | `simulation/run_stage2_yaw_cap20_20261107.py:9`；`simulation/summarize_stage2_yaw_cap20_20261107.py:10` |
| `stage2_yaw_provenance_20261107` | `simulation/audit_stage2_yaw_provenance_20261107.py:16` |
| `stage2_yaw_stability_20261107` | `simulation/diagnose_mgda_cross_batch_20261107.py:87`；`simulation/diagnose_stage2_fixed_train_stability_20261107.py:15` |
| `step2_surgical_ablation_20261130` | `simulation/diagnostics/step4b_stage2_formal_20261130/milestone_eval.py:15` |
| `step2b_c1_clean_20261130` | `simulation/diagnostics/pcseg_uav_v3_overnight_20261201/audit_config.py:51`；`simulation/diagnostics/step4b_stage2_formal_20261130/milestone_eval.py:16` |
| `step3_stage1_20ep_20261130` | `simulation/diagnostics/pcseg_uav_v3_overnight_20261201/audit_config.py:51`；`simulation/diagnostics/step4b_stage2_formal_20261130/formal_common.py:8` |
| `step4a_stage2_preflight_20261130` | `simulation/diagnostics/step4b_stage2_formal_20261130/formal_common.py:9`；`simulation/diagnostics/step4b_stage2_formal_20261130/formal_common.py:7` |
| `teb100_model_difference_20261104` | `simulation/diagnose_teb100_model_difference_20261104.py:14` |
| `teb100_path_adherence_20261104` | `simulation/analyze_teb100_path_adherence_20261104.py:12` |

## 永久删除与磁盘变化

执行前逐一检查活跃引用、硬链接、符号链接和进程打开的文件。对冻结权重扫描了 44 个 checkpoint 的元数据。删除后复核两版训练与验证森林的 22,800 个文件，设备、inode、字节数、修改时间和硬链接数均与删除前一致。

| 已删除路径 | 删除前文件块 |
| --- | ---: |
| `data/stage1_uav_mask_retrained` | 1,282,244,608 B |
| `data/forest_hab_15_9_9p1_yaw_v5_20261104.logs` | 455,901,184 B |
| `data/dataset1.zip` | 247,984,128 B |
| `data/test_training` | 47,038,464 B |
| `data/stage2_kappa21_20261104_service.log` | 8,192 B |
| `data/step2_surgical_ablation_20261130` | 8,559,509,504 B |
| `data/path_meanflow_forest_hab_15_9_9p1_kappa2p1_stage2_20261104` | 1,113,649,152 B |
| `data/path_meanflow_uav_canonical_pmta_random_interval_mgda_sgd` | 549,801,984 B |

删除前 `df -h / /home`。

```text
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p3   30G   28G  1.8G  95% /
/dev/nvme0n1p4  416G  342G   54G  87% /home
```

删除后 `df -h / /home`。

```text
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p3   30G   28G  1.8G  95% /
/dev/nvme0n1p4  416G  330G   65G  84% /home
```

共释放 2,897 个唯一文件 inode 对应的 12,256,141,312 B 文件块。文件系统可用空间差以 `df -B1 / /home` 实测为准，另包含目录块等开销。根分区在删除窗口内的可用空间差为 0 B。

仍依赖的授权候选保留在原路径。两份大权重目录 `step2b_c1_clean_20261130` 与 `step4a_stage2_preflight_20261130` 分别是冻结 Clean Stage 1 里程碑和正式 Stage 2 评测的输入。旧目录 `step2_surgical_ablation_20261130` 的诊断源码及固定验证表继续保留，依赖已清理权重的早期独立实验无法按原路径重跑。

| 保留的删除候选 | 具体原因 |
| --- | --- |
| `data/step2b_c1_clean_20261130` | `step3_stage1_20ep_20261130` 的续接输入及 `Clean_S1_ep02` 复评。 |
| `data/step4a_stage2_preflight_20261130` | `step4b_stage2_formal_20261130/formal_common.py` 引入的 u500 检查点。 |
| `data/path_meanflow_uav_canonical_mgda_sgd` | `simulation/live_planning.py` 默认 Stage 2 与 PMTA 脚本的 Stage 1 先验。 |
| `data/path_meanflow_forest_hab_15_9_9p1_20261101` | TEB100 与 yaw 规则评测直接读取旧 Stage 1/2。 |
| `data/path_meanflow` | `baselines/evaluate.py` 的 Stage 1/2 默认检查点。 |
| `data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105` | Hist S2 50k 的 checkpoint 元数据、基线审计和现有回归都引用该目录。 |
| `data/path_meanflow_forest_map_stage2_20261028` | `baselines/evaluate_current_forest.py` 默认权重。 |
| `data/forest_hab_15_9_9p1_20261031` | 冻结数据生成来源清单与仍运行的 8765 浏览器。 |
| `data/forest_hab_15_9_9p1_20261031.logs` | 8765 浏览器进程仍把 stdout 和 stderr 写入 `web-viewer.log`。 |

小型数据保留 `dataset1`、`forest`、`sim_dataset`、`stage1_combined`、`stage1_combined_with_stability`、`terrain_dataset` 和 `uneven`，因为既有数据准备、模拟、基线或诊断入口仍引用它们。

## 数据和权重挂载

`data/datasets/MANIFEST.json` 记录两个相对符号链接。每份数据均为 100 个训练环境、100 个验证环境，栅格 100 × 100。两份地形张量通道均为 `elevation, normal_x, normal_y, normal_z`。pcseg 版另外提供单独的布尔 `obstacle_mask`，原版保留原始通道。

`data/releases/MANIFEST.json` 记录 7 个硬链接的来源、角色、SHA-256 和五场景实测分母及分项。已逐一确认发布文件和源权重是同一个 inode。六组权重复用近期冻结实测，Hist S2 50k 在 RTX 2060 上用同一评测脚本和冻结输入补测。场景 A/B/C/D/E 分母为 1000/1000/100/100/30，D/E 为压力诊断。以下是 Visible Gate 选择后通过联合约束（曲率上限 1.6 m⁻¹）的题数，包含 fallback 被离线裁判判为通过的题。

| 发布权重 | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| `forest_stage2_main.pth` | 473 | 327 | 66 | 34 | 21 |
| `forest_stage2_balanced.pth` | 491 | 330 | 66 | 33 | 22 |
| `forest_stage2_strict_curv.pth` | 504 | 335 | 72 | 33 | 21 |
| `forest_stage1_prior.pth` | 147 | 111 | 16 | 5 | 5 |
| `baseline_pcseg_v3_u11700.pth` | 528 | 362 | 70 | 27 | 22 |
| `baseline_clean_s2_u7200.pth` | 506 | 352 | 58 | 24 | 20 |
| `baseline_hist_s2_50k.pth` | 233 | 125 | 36 | 13 | 11 |

跨仓库使用 ROS 环境导入 `terrain_dataset_generator.py` 成功。AST 语法检查和实际动态加载 `geometry/pointcloud_segmentation.py` 均通过。清理后用 Python `urllib` 检查 8788，`/api/health` 和 `/api/catalog` 均返回 HTTP 200。目录含 10 个模型，默认 `v3b_s2_u10000`，中文模型名 UTF-8 解码正常。
