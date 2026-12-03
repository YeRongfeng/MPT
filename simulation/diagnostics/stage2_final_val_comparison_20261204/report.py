"""Format the Task 18E Markdown tables and their measurement notes."""

from baselines.batch2b_validation import fmt, markdown_row
from simulation.diagnostics.stage2_final_val_comparison_20261204.summarize import (
    ASTAR, ETA, HERE, MODES, MODE_LABELS, PILOT, RATE_COLUMNS, STRICT,
)


def table(columns, rows):
    return "\n".join([markdown_row(*columns), markdown_row(*(["---"] * len(columns))),
                      *(markdown_row(*row) for row in rows)])


def count_cell(data, field):
    return f'{data["counts"][field]}/{data["n"]}'


def mean_cell(row, device, field):
    return fmt(row[device][field]["mean"]) if device in row else "—"


def metrics_table(rows, screen):
    timing = ("CUDA ms", "CPU ms", "Setup CUDA / CPU ms") if screen else ("RTX 2060 ms", "CPU ms¹")
    columns = ("方法", *(label for label, _ in RATE_COLUMNS), "放行精度 1.6 / 2.1",
               "Len m", "Peak κ m⁻¹", *timing)
    values = []
    for row in rows:
        quality = row[row["quality_device"]]
        precision = " / ".join(f"{value:.1%}" if value is not None else "—"
                               for value in quality["precision"].values())
        query = [mean_cell(row, device, "query_time_ms") for device in ("cuda", "cpu")]
        if screen:
            query.append(" / ".join(mean_cell(row, device, "setup_time_ms") for device in ("cuda", "cpu")))
        elif row["name"] == ASTAR:
            query[1] = fmt(row["query_reference"]["query_time_ms"]["mean"])
        values.append((row["name"], *(count_cell(quality, field) for _, field in RATE_COLUMNS),
                       precision, fmt(quality["path_length_m"]["mean"]), fmt(quality["peak_curvature"]["mean"]),
                       *query))
    return table(columns, values)


def interval_cell(delta):
    low, high = delta["ci95_pp"]
    return f'{delta["delta_pp"]:+.2f} [{low:+.2f}, {high:+.2f}]'


def write_report(data):
    screen, full = (data["tables"][tag] for tag in ("screen", "full"))
    model = data["highlights"]
    frontier = data["pareto"]
    front_lines = [
        f"- {MODE_LABELS[mode]} · " + "、".join(
            f'{p["name"].removeprefix("Path MeanFlow ")}（{p["query_ms"]:.2f} ms，{p["strict_pct"]:.1f}%）'
            for p in sorted(frontier[mode], key=lambda p: p["query_ms"]) if p["pareto"])
        for mode in MODES
    ]
    astar = data["astar"]
    astar_n = astar["counts"][MODES[0]]
    estimate_min = astar["full_estimated_seconds"] / 60
    scope = (f"固定子集实测外推约 {estimate_min:.1f} 分钟，因此采用每地形排序第 3、8 题，共 {astar_n} 题/档。"
             if astar_n == 200 else
             f"先测每地形排序第 3、8 题，外推约 {estimate_min:.1f} 分钟，随后补齐到 {astar_n:,} 题/档。")
    astar_counts = [count_cell(next(row["cpu"] for row in full[mode] if row["name"] == ASTAR), STRICT)
                    for mode in MODES]
    lines = [
        "# Task 18E · Stage 2+ 最终开发集对比", "",
        f'**Hybrid u15000** 的 Gate@16 Strict 1.6 为静态 **{model["hybrid_gate_static"]}/1,000**、'
        f'动态 **{model["hybrid_gate_dynamic"]}/1,000**，合计 **{model["hybrid_gate_total"]:,}/2,000**。'
        f'固定 20 题中为 **{model["hybrid_screen_static"]}/20 + {model["hybrid_screen_dynamic"]}/20**。'
        f'相对同更新数的 Baseline u15000，静动合计差为 {interval_cell(model["hybrid_vs_baseline"])} 个百分点。'
        f'相对 CurvMargin-Only u12500 多通过 3/2,000 题，差为 '
        f'{interval_cell(model["hybrid_vs_curv"]["Gate@16"])} 个百分点。'
        "这 3 题决定冻结规则下的排序，地形配对 95% 区间跨零。",
        "",
        "综合推荐沿用 Task 18D 的冻结排序。CurvMargin-Only u12500 的静态 Gate@16 为 622/1,000，"
        "Hybrid 动态多通过 9 题。两款在固定 20 题的静动合计均为 22/40。"
        "Full u15000 的 K=1 合计为 647/2,000，Hybrid 为 614/2,000。"
        f"Neural A* + Spline Fit 的 Strict 1.6 为静态 {astar_counts[0]}、动态 {astar_counts[1]}。"
        "Hybrid 的正式 Stage 2 准入仍待满足，训练内 stage2_best.pth 留在 u0。"
        " [Task 18D](../stage2_hybrid_cf_curv_20261204/REPORT.md)"
        " · [Stage 2 协议](../../../docs/research/STAGE2_RESEARCH_PROTOCOL.md)",
        "",
        "## 表 1 · 固定 20 题双端延迟", "",
        "每个观测档各有 20 题。质量采用 CUDA 记录，CPU 方法采用 Batch 2A 的 CPU 记录。"
        "同一行的 CPU 与 CUDA 延迟使用同一题单。— 表示该端没有测量。"
        "Batch 2B 和新补测 Path MeanFlow 的 CPU 为 i7-1165G7 单计算线程。"
        "Setup 按 CUDA / CPU 分列。 [20 题题单](../baselines_batch2a_20261203/tasks.json)"
        " · [Batch 2A](../baselines_batch2a_20261203/REPORT.md)"
        " · [Batch 2B](../baselines_batch2b_20261203/REPORT.md)", "",
    ]
    for mode in MODES:
        lines += [f"### {mode}", "", metrics_table(screen[mode], screen=True), ""]
    lines += ["## 表 2 · 1,000 题开发集方法对比", "",
              "各档共 100 地形 × 10 题，并包含有明确起终位姿的 100 道 path_0。"
              "生成式基线分别报告 K=1 和 Gate@16，确定性样条与 Neural A* 每题单次规划。"
              "确定性样条、CFM 和 DDIM 沿用 Batch 2B 的地形 CNN、走廊分支、DiT、边界锁定样条及各自权重。"
              f"Spline-DDIM 用 NFE=20、η={ETA:g}，沿用 Batch 2B 已选步长。"
              "步长筛选的六道开发题在完整开发集内。 [步长筛选](../baselines_batch2b_20261203/guidance_selection.json)", "",
              f"¹ Neural A* + Spline Fit 由 {astar['workers']} 个单线程 CPU worker 评测。{scope}"
              f"实际墙钟 {astar['wall_seconds'] / 60:.1f} 分钟。CPU Query 沿用 Batch 2A 20 题单线程实测。"
              " [Batch 2A 延迟](../baselines_batch2a_20261203/REPORT.md)", ""]
    for mode in MODES:
        lines += [f"### {mode}", "", metrics_table(full[mode], screen=False), ""]
    lines += ["## 表 3 · 1,000 题 Stage 2 消融", "",
              "各行 Δ 对应该更新数的 Baseline，单位为百分点。95% 区间按 100 个地形配对 bootstrap，"
              "共 10,000 次抽样，随机种子 20260821。静态、动态与合计使用同一组地形索引。"
              "Forb、Stab、Curv 1.6 和 Strict 2.1 单元格依次列静态 / 动态百分比。", "",
              "每个配方各有一个训练种子。同更新数对应相同的名义反向轨迹预算。"
              "CurvMargin-Only u10k、u12.5k 的实际反向轨迹分别为 159,984 和 199,980 条。"
              "冻结发布 Baseline 使用归档入口，验证频率和请求过滤规则与现行配方存在差异。"
              "相对 Baseline 的差值覆盖这些配方和入口差异。", "",
              "Full 为 2-Pair、每步另有 8 条无梯度提案，Hybrid 为 1-Pair + 2-Diverse、每步另有 4 条。"
              "Full 与 Hybrid 的差值描述整个配方，配方同时改变了配对数、独立地形数与参考路径选法。"
              "CF-Only 和 CurvMargin-Only 有 u10k、u12.5k 两个预算。"
              " [Task 18C](../stage2_2x2_ablation_20261204/REPORT.md)", ""]
    fields = ("forb_ok", "stab_ok", "curv_1p6_ok", "strict_2p1_ok")
    for count, sampling in PILOT.MODE_LABELS.items():
        rows = [
            (row["name"], *(count_cell(row["modes"][mode], STRICT) for mode in MODES),
             f'{row["strict_total"]:,}/2,000',
             *(" / ".join(f'{100 * row["modes"][mode]["counts"][field] / row["modes"][mode]["n"]:.1f}'
                          for mode in MODES) for field in fields),
             *(interval_cell(row["paired_vs_baseline"][mode]) for mode in (*MODES, "combined")))
            for row in data["ablation"] if row["candidates"] == count
        ]
        lines += [f"### {sampling}", "",
                  table(("快照", "静态 Strict 1.6", "动态 Strict 1.6", "合计",
                         "Forb %", "Stab %", "Curv 1.6 %", "Strict 2.1 %",
                         "静态 Δ [95%]", "动态 Δ [95%]", "合计 Δ [95%]"), rows), ""]
    lines += [
        "## 延迟与轨迹图", "",
        "实测前沿使用表 2 和表 3 中完整 1,000 题的 Strict 1.6 和各方法可用设备的 Query 均值。"
        "静态组中 CurvMargin-Only u12500 的均值延迟为 11.67 ms，通过率 62.2%，"
        "两项实测值均优于 Hybrid u15000 的 11.77 ms 与 61.6%。"
        "动态组 Hybrid u15000 进入计算出的前沿。近邻模型来自各自计时批次，毫秒均值排序对计时波动敏感。"
        "Neural A* + Spline Fit 的纵轴为本次 1,000 题质量，横轴为 Batch 2A 的 20 题 CPU Query 均值。"
        "较小题单使用空心标记或 ×，设备与分母见图例和表格。", "",
        *front_lines, "",
        "![Latency versus Strict 1.6](pareto_latency_vs_strict16.png)", "",
        "四道轨迹图均为 Baseline u10000 Strict 失败、Hybrid u15000 Strict 通过的配对开发题。"
        "虚线表示 Baseline 门控拒放时排名第一的候选。每张图标出该条轨迹的解析峰值曲率、"
        "最小稳定裕量以及全图占用净空判定。动态增加的障碍以橙色显示。", "",
        "![Baseline versus Hybrid](qualitative_baseline_vs_hybrid.png)", "",
        "## 审计口径与 Uneven Planner 备注", "",
        "- mask_seed=20260821，p_mask=1.0。相同题目在两个观测档跨模型使用相同端点和观测。"
        "Visible Gate 使用 598 个位置，审计曲线使用 1,001 个解析样本。Raw 折线的峰值为差分估计，"
        "切向跳变算曲率失败。Clear 检查完整物理占用，Forb 检查可见可通行区及边界，"
        "Stab 要求 yaw-v5 全图最小稳定裕量大于零。Strict 联合这三项与端点位置、航向、曲率及有限值。"
        "放行精度以 Found 为分母，Len 和 Peak κ 对返回路径求均值。", "",
        "- Query 含适用的生成、搜索、解码、后处理、门控和结果回传，CUDA 计入设备同步。"
        "均值使用所有有计时值的题目，规划前早退的 Query 值可能为 0。"
        "Setup 含方法各自的规划输入准备。Uneven 的 Setup 含 PCD 和原生建图。"
        "共享观测、权重一次性加载和完整物理审计在计时范围之外。缓存行来自各自测量批次。"
        "Batch 2B 神经基线经可见法向插值，Path MeanFlow K=1 沿用原适配器的栅格插值和设备端源噪声。", "",
        "- Uneven Planner 的 Batch 2A 配置与原生森林 YAML 均为后端 max_kap=2.1 m⁻¹，"
        "以采样曲率平方减上限平方作为增广拉格朗日约束。"
        "前端轴距 0.26 m、转角上限 0.50 rad，Dubins 接驳半径为 0.26/tan(0.50) ≈ 0.476 m，"
        "对应约 2.10 m⁻¹，供 Stage 3 比较 1.6 m⁻¹ 配置时参考。"
        " [评测 YAML](../../../baselines/uneven_ros/config/run_all.yaml#L25)"
        " · [原生森林 YAML](../../../baselines/third_party/uneven_planner_original/src/uneven_planner/plan_manager/params/run_forest.yaml#L26)"
        " · [前端](../../../baselines/third_party/uneven_planner_original/src/uneven_planner/front_end/src/kino_astar.cpp#L17)"
        " · [后端](../../../baselines/third_party/uneven_planner_original/src/uneven_planner/back_end/src/alm_traj_opt.cpp#L888)", "",
        "结果范围为冻结森林开发集。Studio 默认使用 forest_stage2_main，两份候选直接读取 runs/ 权重。"
        " [结构化汇总](summary.json) · [评测入口](evaluate.py) · [汇总入口](summarize.py)"
        " · [绘图入口](figures.py)", "",
    ]
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
