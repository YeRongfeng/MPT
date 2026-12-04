"""Write the CA20 report, summary, and paper figures from the completed caches."""

import argparse

from .evaluate import HERE, NATIVE, OURS, STRICT, paired_keys
from .figures import FIGURES, PLOT_METHODS, plot_pareto, plot_scenes, status
from .summarize import (
    METHODS, build_summary, interval_text, load_results, rate, report_budgets,
    report_cpu, report_stage2, report_table, report_test_c, write_json,
)


def paired_effects(data):
    lines = [
        "| 对照 | 100 地形 ΔStrict [95% CI], pp | 1,000 题 ΔStrict [95% CI], pp |",
        "| --- | ---: | ---: |",
    ]
    for method, name in METHODS.items():
        if method == OURS:
            continue
        cells = []
        for table in ("table_iii_a", "table_iii_b"):
            rows = data[table]
            if method not in rows:
                cells.append("—")
                continue
            ours, other = rows[OURS], rows[method]
            delta = 100 * (ours["counts"][STRICT] - other["counts"][STRICT]) / ours["n"]
            ci = interval_text(other["ours_minus_method_ci95"][STRICT], signed=True)
            cells.append(f"{delta:+.2f} {ci}")
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def case_tables(scenes):
    lines = []
    for (environment, path_id), methods in scenes.items():
        lines.extend(["", f"### {environment} / path_{path_id}", "",
                      "| 方法 | Strict 审计 | Clear | Forb | Stab | Curv | SE(2) | κ (m⁻¹) | S (m) | 长度 (m) | 撞新增障碍 | Gate 候选 |",
                      "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |"])
        for method, row in methods.items():
            values = []
            for field in ("clear_ok", "forb_ok", "stab_ok", "curv_1p6_ok", "yaw_ok"):
                values.append(("✓" if row[field] else "×") if row["found"] else "—")
            if row["found"]:
                values.extend(f"{row[field]:.3f}" for field in
                              ("peak_curvature", "min_stability_margin", "path_length_m"))
            else:
                values.extend(["—"] * 3)
            values.append(("是" if row["hits_added_obstacle"] else "否") if row["found"] else "—")
            gate = row.get("gate_passed_count")
            values.append(f"{gate}/16" if gate is not None else "—")
            lines.append(f"| {METHODS[method]} | {status(row)} | {' | '.join(values)} |")
    return "\n".join(lines)


def curve_fallback_notes(data):
    parts = []
    for method in NATIVE:
        row = data["table_iii_a"][method]
        fallbacks = row["curvature_sources"].get("sampled_xy_estimate", 0)
        timeout = row["failure_reasons"].get("timeout", 0)
        parts.append(f"- {METHODS[method]} 返回 {row['counts']['found']}/100 条路径，"
                     f"超时 {timeout}/100，折线回退 {fallbacks}/100。")
    return "\n".join(parts)


def extremes(data):
    paired = data["table_iii_a"]
    full = data["table_iii_b"]
    best_paired = max(row["counts"][STRICT] for row in paired.values())
    best_full = max(row["counts"][STRICT] for row in full.values())
    paired_names = "、".join(METHODS[name] for name, row in paired.items() if row["counts"][STRICT] == best_paired)
    full_names = "、".join(METHODS[name] for name, row in full.items() if row["counts"][STRICT] == best_full)
    return (f"100 地形严格配对中，最高 Strict 1.6 为 **{best_paired}/100**（{paired_names}）。"
            f"在覆盖 1,000 题的方法中，最高为 **{best_full}/1,000**（{full_names}）。"
            f"Hybrid 的首个源在 Test-B 通过 **{rate(data['stage2'][OURS]['1'], STRICT)}**，"
            f"Gate@16 放行后通过 **{rate(full[OURS], STRICT)}**。")


def hybrid_control_effect(data):
    cells = []
    for k, label in (("1", "K=1"), ("16", "Gate@16")):
        hybrid = data["stage2"][OURS][k]
        control = data["stage2"]["baseline_u15k"][k]
        point = 100 * (hybrid["counts"][STRICT] - control["counts"][STRICT]) / hybrid["n"]
        ci = interval_text(hybrid["minus_matched_baseline_ci95"][STRICT], signed=True)
        cells.append(f"{label} 为 {point:+.2f} pp（95% CI {ci}）")
    return f"Hybrid 相对同更新数 Baseline 的 Strict 1.6 配对差，{'，'.join(cells)}。"


def render_report(data, scenes):
    return f"""# Task 20 · CA20 独立测试

{extremes(data)}

测试集包含 100 个互不重叠的加州陡坡森林地形，每个地形有 10 个冻结 SE(2) 请求。正式主对比使用 `Test-B` 的动态部分观测。所有规划器从保存的任务端点和 Studio 冻结观测派生输入，观测生成不读取参考轨迹。`mask_seed=source_seed=20261202`，`p_mask=1.0`，`require_trajectory_clear=false`，附加障碍为 `corridor_dynamic`。保持开发阶段锁定的权重和超参数。 [数据集冻结记录](../dataset_test_ca20_20261202/REPORT.md) · [评估入口](evaluate.py) · [完整摘要](summary.json)

## Table III-A · 七方法严格配对，100 地形

每个地形使用 `path_0`。所有质量指标均来自这 100 个相同请求。

{report_table(data, full=False)}

## Table III-B · 五方法全量扩展，1,000 题

全量覆盖全部 100 地形的 10 个任务。Strict 1.6 后的区间为按地形抽样的 95% bootstrap 区间。两项原生规划器使用 III-A 的覆盖范围。

{report_table(data, full=True)}

Forb 要求通过冻结可见可通行区和安全边界，Stab 要求完整 36 航向稳定性场的最小裕量大于零，Curv 1.6 采用 1,001 点解析平面曲率上限 1.6 m⁻¹。Strict 1.6 联合这三项、静态 PCSEG 和附加障碍的完整净空、有限值及端点位姿。拒放、无路径和超时计入各列的请求分母。Prec. 以实际返回路径为分母。Visible Gate 以可见法向和 598 个可见性检查点选路，完整稳定性场只参与离线审计。 [共同评分器](../../../baselines/common.py) · [Visible Gate](../../../path_meanflow/inference/visible_gate.py) · [术语](../../../docs/research/METHOD_NOMENCLATURE.md)

DDIM 表项中的 η 是锁定的可见引导步长。 [DDIM 推理实现](../../../baselines/neural_baselines.py)

### Hybrid 相对其他方法的配对差

每次重复有放回地抽 100 个地形，保留每个地形在该队列内的全部题。各方法共享同一组地形索引。区间取 10,000 次重复的第 2.5 和 97.5 百分位，单位为百分点。各列绝对区间与配对差区间均在 `summary.json`。

{paired_effects(data)}

### 计时口径

- 四个 GPU 方法使用 RTX 2060，Query 经 CUDA 同步，含模型前向、解码、适用的引导和门控。Setup 含模型输入准备，DDIM 还含可见距离场。通用观测生成、模型加载和离线物理审计在计时之外。CUDA 评估时同机运行了原生规划分片。
- Neural A* 的质量来自四进程全量评估。III-A、III-B 和图中使用另行测量的 20 题单线程 CPU 延迟。其余四个学习方法在相同 20 题测 CPU，题单为 `env000000..env000019/path_0`。CPU 为 Intel Core i7‑1165G7。
- 在输入准备阶段就判定无法请求推理或搜索时，Query 记为 0，已耗时间计入 Setup。
- Uneven 的 Setup 为可见 PCD 导出与原生 SO(2) 建图，Query 为原生搜索与 ALM 优化阶段的墙钟。单题 ROS 超过 180 s 时记失败。日志缺失的阶段保留为空，相关均值显示测到的题数。T-Hybrid 的 Setup 为文件导出，Query 为原生 CLI 调用和后续样条拟合。两种原生规划器各用四分片并行，所报延迟是在该并行负载下的逐题墙钟。
- T-Hybrid 原适配器可返回安全折线。在出现折线回退时，共同评分器将切向不连续判为曲率失败，采样峰值只作描述。Uneven 和拟合路径使用原生曲线的解析导数。

{curve_fallback_notes(data)}

{report_cpu(data)}

![CA20 Test-B 七方法延迟对 Strict 1.6](ca20_pareto_7methods.png)

实心点对应 1,000 题，空心点对应 100 地形严格配对。Hybrid 同时标出 K=1 和 Gate@16 两个运行点。每条前沿只使用对应队列内的点。图的横轴为 Query，Uneven 的 Setup 单独标注。

## 表 2 · Stage 2、提案预算与全观测参考

### Stage 2 锁定权重消融，Test-B 1,000 题

u12.5k 两个单因素权重与同训练更新数的发布权重 `forest_stage2_balanced.pth` 配对，u15k 两个联合权重与 `forest_stage2_strict_curv.pth` 配对。各比较固定相同题目、观测、源提案和推理档位。ΔStrict 的地形配对区间单位为百分点。结果用于报告独立测试表现，Stage 2 论文准入沿用开发验证协议。 [既有开发对照](../stage2_2x2_ablation_20261204/REPORT.md) · [Stage 2 研究协议](../../../docs/research/STAGE2_RESEARCH_PROTOCOL.md)

{hybrid_control_effect(data)}

{report_stage2(data)}

### Hybrid u15k 嵌套提案预算，Test-B 1,000 题

质量使用一批 16 个提案的前缀。K=1 直接返回首个提案，K≥2 通过 Visible Gate 决定放行和选路。Oracle Safe@K 统计前 K 个提案中至少有一条通过完整离线审计的请求。各档延迟实测对应 K 的推理，CPU 使用同一固定 20 题。

{report_budgets(data)}

### Test-C 全观测参考，100 地形

对同一批 `path_0` 请求提供完整观测，采用 Test-C 冻结设置，无新增障碍。这个参考同时改变观测完整性与附加障碍条件。

{report_test_c(data)}

## 四个加州陡坡场景

四个场景来自 III-A 同题子集。图使用逐题缓存中的实测 XY。前两图涵盖 T-Hybrid 返回路径的两题。后两图分别展示 Hybrid 的门控拒放和放行后稳定性失败，同题均有其他方法通过。无路径、拒放与超时在卡片上标明，κ 为峰值曲率，S 为完整航向场最小稳定裕量。

![CA20 四地形六方法实测轨迹](ca20_4scenes_all_baselines.png)
{case_tables(scenes)}

## 复现与完整性

逐题记录存于 `runs/ca20_heldout_benchmark_20261204/`，`summary.json` 保存冻结队列、权重、分母、时间分布、失败分类和区间。汇总核对每组的完整冻结题单、配对端点、观测元数据、解析曲率来源和 Oracle 的前缀单调性。

从项目根目录运行。CPU 计时在原生四分片、Neural A* 质量和 CUDA 评估结束后单独执行。

```bash
export TMPDIR=/home/sdu/tmp MPLCONFIGDIR=/home/sdu/tmp/matplotlib
export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/home/sdu/miniconda3/envs/vim/bin/python
module=simulation.diagnostics.ca20_heldout_benchmark_20261204
"$python" -m "$module.evaluate" uneven_planner
"$python" -m "$module.evaluate" t_hybrid_astar_smooth
"$python" -m "$module.evaluate" neural_astar_spline
"$python" -m "$module.evaluate" cuda
taskset -c 4 "$python" -m "$module.evaluate" cpu
"$python" -m "$module.report" {" ".join(key[0] for key in scenes)}
"$python" -m pytest -q tests/
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs=4, metavar="ENVIRONMENT")
    args = parser.parse_args()
    scene_keys = [(env, 0) for env in args.scene]
    if len(set(scene_keys)) != 4 or not set(scene_keys) <= set(paired_keys()):
        raise ValueError("Choose four distinct environments from the paired Test-B task list")
    methods, stage2, cpu, full_observation = load_results()
    data = build_summary(methods, stage2, cpu, full_observation)
    scenes = {key: {method: methods[method][key] for method in PLOT_METHODS} for key in scene_keys}
    data["scenes"] = [
        dict(environment=key[0], path_id=key[1], methods={
            method: {field: value for field, value in row.items() if field not in ("xy", "observation", "diagnostic_tail")}
            for method, row in rows.items()
        })
        for key, rows in scenes.items()
    ]
    plot_pareto(data)
    plot_scenes(scenes)
    write_json(HERE / "summary.json", data)
    (HERE / "REPORT.md").write_text(render_report(data, scenes), encoding="utf-8")
    print(f"Wrote REPORT.md, summary.json and {', '.join(FIGURES)} to {HERE}")


if __name__ == "__main__":
    main()
