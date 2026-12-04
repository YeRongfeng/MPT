"""Evaluate Task 18B on the frozen early continuation development requests."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from path_meanflow.training.checkpoints import load_checkpoint
from simulation.benchmarks.val_stage2_ablation import validation


HERE = Path(__file__).resolve().parent
RUN = Path("runs/stage2_cf_curv_full")
MILESTONES = ("step_7500", "step_10000", "step_12500", "step_15000")
HISTORICAL_CONTROL = "Early screen at 3000 updates"
CONTROLS = ("frozen", HISTORICAL_CONTROL)
FIELDS = ("forb_ok", "stab_ok", "curv_1p6_ok", "curv_2p1_ok", validation.STRICT, "strict_2p1_ok")
LABELS = {"frozen": "forest_stage2_main (step_10000)", HISTORICAL_CONTROL: HISTORICAL_CONTROL}

OBJECTIVES = "FSK"
VALIDITY_FIELDS = ("strict_valid_rate", "forbidden_ok_rate", "stability_ok_rate", "curvature_ok_rate")
REGRESSION_FIELDS = ("strict_to_invalid", "forbidden_regression", "stability_regression", "curvature_regression")


def row(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def training_rows(steps, label):
    for offset in range(0, len(steps), 1000):
        chunk = steps[offset:offset + 1000]
        alpha = " / ".join(f"{mean(row[f'alpha_{c}'] for row in chunk):.3f}" for c in OBJECTIVES)
        inactive = mean(row["raw_grad_norm_K"] <= 1e-12 for row in chunk)
        zero_weight = mean(row["alpha_K"] <= 1e-8 for row in chunk)
        costs = [" / ".join(f"{mean(row[f'{kind}_L_{c}'] for row in chunk):.4f}" for c in OBJECTIVES)
                 for kind in ("base", "cf")]
        yield row(label, f"{offset + 1}–{offset + len(chunk)}", alpha, f"{inactive:.1%}",
                           f"{zero_weight:.1%}", f"{mean(row['cf_placed_ratio'] for row in chunk):.1%}", *costs)


def validation_rows(validations):
    initial = validations[0]["validation"]
    for entry in validations:
        scores = entry["validation"]
        rates = [f"{scores[k]:.1%} ({100 * (scores[k] - initial[k]):+.1f})"
                 for k in ("safe_at_1", "safe_at_k", *VALIDITY_FIELDS)]
        regressions = [f"{scores[k + '_count']}/{scores[k + '_denominator']} ({scores[k + '_rate']:.1%})"
                       for k in REGRESSION_FIELDS]
        yield row(entry["update"], *rates, *regressions, "通过" if entry["admissible"] else "未通过")


def read_history():
    history = validation.read(RUN / "history.json")
    if [record["update"] for record in history["steps"]] != list(range(1, 15001)):
        raise ValueError("Expected 15,000 consecutive training updates")
    if [record["update"] for record in history["validation"]] != list(range(0, 15001, 500)):
        raise ValueError("Expected fixed validation every 500 updates")
    return history


def plot_training(history):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    steps = history["steps"]
    validations = history["validation"]
    updates = [entry["update"] for entry in validations]
    windows = range(500, 15001, 500)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout="constrained")
    for ax, prefix, title in zip(axes[0], ("alpha_", "base_L_", "cf_L_"),
                                ("MGDA weights", "Base loss", "Counterfactual loss"), strict=True):
        for objective in OBJECTIVES:
            values = [entry[prefix + objective] for entry in steps]
            ax.plot(windows, np.mean(np.reshape(values, (-1, 500)), axis=1), label=objective)
        ax.set(ylabel=title)
    for ax, fields, labels, title in (
        (axes[1, 0], ("safe_at_1", "safe_at_k"), ("Safe@1", "Oracle Safe@16"), "Task pass rate (%)"),
        (axes[1, 1], VALIDITY_FIELDS, ("Strict 1.6", "Forb", "Stab", "Curv 1.6"), "Proposal pass rate (%)"),
        (axes[1, 2], tuple(f"{name}_rate" for name in REGRESSION_FIELDS),
         ("Strict 1.6", "Forb", "Stab", "Curv 1.6"), "Stage 1 paired regression (%)"),
    ):
        for field, label in zip(fields, labels, strict=True):
            ax.plot(updates, [100 * entry["validation"][field] for entry in validations], label=label)
        ax.set(ylabel=title)
    axes[1, 2].axhline(5, color="0.4", linestyle="--", linewidth=0.8)
    for ax in axes.flat:
        ax.axvline(5000, color="0.4", linestyle=":", linewidth=0.8)
        ax.set(xlabel="SGD update", xlim=(0, 15000), xticks=range(0, 15001, 3000))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(HERE / "training.png", dpi=160)
    plt.close(fig)


def baseline_rows(mode, screen):
    reference = screen[mode, "frozen", 1]
    baseline = Path("simulation/benchmarks/val_baselines")
    comparisons = (
        ("T-Hybrid Smooth（CPU）", baseline / f"classic/records/t_hybrid_astar_smooth_{mode}.json"),
        ("Neural A* Spline（CPU）", baseline / f"classic/records/neural_astar_spline_{mode}.json"),
        ("DDIM+Guidance K=1", baseline / f"records/cuda_{mode}_06_spline_ddim_guidance.json"),
        ("DDIM+Guidance Gate@16", baseline / f"records/cuda_{mode}_07_spline_ddim_guidance.json"),
        ("Det. Spline S2", baseline / f"records/cuda_{mode}_01_det_spline_reg.json"),
        ("CFM-ODE NFE=20 K=1", baseline / f"records/cuda_{mode}_04_cfm_ode_nfe20.json"),
        ("CFM-ODE NFE=20 Gate@16", baseline / f"records/cuda_{mode}_05_cfm_ode_nfe20.json"),
    )
    for label, path in comparisons:
        if path.is_file():
            yield validation.table_row(label, validation.reference(mode, path, reference))


def historical_results(keys, tag):
    results = {}
    for mode in validation.MODES:
        path = RUN / f"historical_{tag}_{mode}.json"
        payload = validation.read(path)
        if (payload["split"], payload["mask_seed"], payload["mode"]) != ("val", validation.SEED, mode):
            raise ValueError(f"Wrong historical validation protocol in {path}")
        for arm, count in zip(payload["arms"], validation.METHODS, strict=True):
            if (arm["name"], arm["count"]) != (HISTORICAL_CONTROL, count):
                raise ValueError(f"Wrong historical control in {path}")
            if [validation.key(record) for record in arm["records"]] != keys:
                raise ValueError(f"Wrong historical task order in {path}")
            results[mode, HISTORICAL_CONTROL, count] = arm["records"]
    return results


def rank(name, screen):
    gate = [sum(r[validation.STRICT] for r in screen[mode, name, 16]) for mode in validation.MODES]
    single = sum(r[validation.STRICT] for mode in validation.MODES for r in screen[mode, name, 1])
    return sum(gate), gate[1], single, -int(name.removeprefix("step_"))


def counts_and_intervals(old, new, excluded):
    for field in FIELDS:
        gained, lost, delta, low, high = validation.paired_delta(old, new, excluded, field=field)
        yield f"{delta:+.1f} [{low:+.1f}, {high:+.1f}]", gained, lost


def sample_terrains(keys, excluded):
    by_terrain = defaultdict(list)
    for index, key in enumerate(keys):
        by_terrain[key[0]].append(-1 if key in excluded else index)
    groups = np.array(list(by_terrain.values()))
    sampled = np.random.default_rng(validation.SEED).integers(len(groups), size=(10_000, len(groups)))
    return groups[sampled].reshape(len(sampled), -1)


def conditional_and_tail(rows, samples):
    values = np.array([[r["found"], r[validation.STRICT], r["strict_2p1_ok"],
                        r["peak_curvature"] if r["found"] else np.nan, r["query_time_ms"]] for r in rows]
                      + [[0, 0, 0, np.nan, np.nan]])

    def summarize(batch):
        totals = batch[..., :3].sum(axis=-2)
        precision = 100 * totals[..., 1:] / totals[..., :1]
        peak = np.nanpercentile(batch[..., 3], 95, axis=-1)
        latency = np.nanpercentile(batch[..., 4], 95, axis=-1)
        return np.column_stack((precision, peak, latency))

    included = np.unique(samples[samples >= 0])
    point = summarize(values[included][None, ...])[0]
    draws = np.concatenate([summarize(values[chunk]) for chunk in np.array_split(samples, 40)])
    return point, draws


def compare(full, names, screen_keys, full_keys):
    excluded = set(screen_keys)
    samples = sample_terrains(full_keys, excluded)
    paired, secondary, distributions = [], [], []
    for mode in validation.MODES:
        for count, label in validation.MODE_LABELS.items():
            arms = {name: full[mode, name, count] for name in (*CONTROLS, *names)}
            statistics = {name: conditional_and_tail(rows, samples) for name, rows in arms.items()}
            for name, rows in arms.items():
                peaks = [r["peak_curvature"] for r in rows if r["found"]]
                latency = [r["query_time_ms"] for r in rows]
                p50, p95, p99 = np.percentile(peaks, [50, 95, 99])
                distributions.append(row(mode, label, LABELS.get(name, name), len(peaks),
                                         *(f"{x:.2f}" for x in (p50, p95, p99, max(peaks))),
                                         *(f"{x:.2f}" for x in np.percentile(latency, [50, 95, 99]))))
            for name in names:
                new_point, new_draws = statistics[name]
                for control in CONTROLS:
                    for skip in (set(), excluded):
                        results = list(counts_and_intervals(arms[control], arms[name], skip))
                        _, gained, lost = results[-2]
                        paired.append(row(mode, label, name, LABELS[control], len(full_keys) - len(skip),
                                          *(item[0] for item in results), f"{gained} / {lost}"))
                    old_point, old_draws = statistics[control]
                    lows, highs = np.percentile(new_draws - old_draws, [2.5, 97.5], axis=0)
                    secondary.append(row(mode, label, name, LABELS[control],
                                         *(f"{delta:+.2f} [{low:+.2f}, {high:+.2f}]"
                                           for delta, low, high in zip(new_point - old_point, lows, highs, strict=True))))
    return paired, secondary, distributions


def report(history, screen_keys, full_keys, screen, full, selected, names, best_update):
    paired, secondary, distributions = compare(full, names, screen_keys, full_keys)
    plot_training(history)
    validations = history["validation"]
    selected_validation = next(entry for entry in validations if entry["update"] == int(selected.removeprefix("step_")))
    excluded = set(screen_keys)

    def changes(name, control, count, field):
        return [validation.paired_delta(full[mode, control, count], full[mode, name, count], excluded, field=field)
                for mode in validation.MODES]

    summary = []
    for name in names:
        for count, label in validation.MODE_LABELS.items():
            differences = [f"{delta:+.1f} [{low:+.1f}, {high:+.1f}]"
                           for _, _, delta, low, high in changes(name, "frozen", count, validation.STRICT)]
            summary.append(row(name, label, *differences))

    def deltas(name, count, field):
        return " / ".join(f"{delta:+.1f}" for _, _, delta, _, _ in changes(name, "frozen", count, field))

    against_18a = [change for count in validation.METHODS for change in changes(selected, HISTORICAL_CONTROL, count, validation.STRICT)]
    zero_crossings = sum(low <= 0 <= high for _, _, _, low, high in against_18a)
    lines = ["# Task 18B · Stage 2 续训与全量开发集验收", "",
             f"已完成的运行在第 5,000 步接续训练，到第 15,000 步结束。20 题筛选选出 **{selected}**。"
             f"该快照{'通过' if selected_validation['admissible'] else '未通过'}相对 Stage 1 的训练内防回退门控。"
             f"`stage2_best` 对应第 {best_update:,} 步。", "",
             "下表为 980 题上相对冻结主权重的 Strict 1.6 变化，单位为百分点。方括号内为地形配对 95% 区间。"
             "`step_10000` 与冻结主权重均使用 10,000 次 Stage 2 更新，差值比较两套配方。", "",
             "| 快照 | 采样 | 静态 | 动态 |", "|---|---|---:|---:|", *summary, "",
             f"同预算 `step_10000` 的 K=1 在 980 题上，Curv 1.6 静态 / 动态变化为 "
             f"{deltas('step_10000', 1, 'curv_1p6_ok')} 个百分点，Stab 为 {deltas('step_10000', 1, 'stab_ok')}，"
             f"Strict 2.1 为 {deltas('step_10000', 1, 'strict_2p1_ok')}。相对 3,000 步的历史筛选对照，"
             f"{selected} 的 Strict 1.6 在两种采样和两种观测下共 4 个对比，其中 {zero_crossings} 个区间包含零。", "",
             "训练只使用 `forest_dev/{train,val}`。复用原 Stage 1 配对基准和任务索引，"
             "恢复 SGD、源噪声、反事实配对及 epoch 内数据顺序。训练曲率目标为 ReLU 1.40 m⁻¹，"
             "使用 600 点计算曲率和低速损失，每步 2 个 context、每个 context 4 个噪声源及各自配对。"
             "开发集评测沿用 1-NFE、598 点 Visible Gate 掩码检查和 1,001 点解析曲率审计。", "",
             "## 0–15,000 步训练与 100 题固定验证", "",
             "虚线标记 step_5000 接续位置。上排每点是此前 500 步的均值。表中基准及反事实 F/S/K 为各组未加权损失。"
             "固定验证使用动态观测，每题 16 个源。Safe@1 统计首条通过，Oracle Safe@16 统计任一条通过。"
             "约束通过率统计全部 1,600 条提案，括号内为相对 Stage 1 的百分点变化。"
             "每项回退以 Stage 1 通过该项的提案为分母，四项均须 ≤ 5%。", "",
             "![训练权重、分组损失、固定验证通过率及配对回退曲线](training.png)", "",
             "| 运行 | 更新 | α_F / α_S / α_K | K 退出 active | α_K 为零 | 放障命中 | 基准 F / S / K | 反事实 F / S / K |",
             "|---|---:|---:|---:|---:|---:|---:|---:|",
             *training_rows(history["steps"], "18B"), "",
             "| 更新 | Safe@1 | Oracle Safe@16 | Strict | Forb | Stab | Curv 1.6 | Strict 回退 | Forb 回退 | Stab 回退 | Curv 回退 | 准入 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
             *validation_rows(validations), "",
             "## 20 题同题筛选", "",
             "沿用 early continuation 的 20 题及排序规则。先比较两种观测的 Gate@16 Strict 1.6 合计，"
             "平局依次比较动态 Gate@16 Strict 1.6、两种观测的 K=1 Strict 1.6 合计和较早更新。"
             "基线复用 经典和神经基线 的逐题记录，校验任务、起终点和观测元数据。"
             "T-Hybrid Smooth 与 Neural A* 的 Query 来自 CPU，其余来自 RTX 2060。"
             " [经典基线](../../val_baselines/classic/REPORT.md) · [神经基线](../../val_baselines/REPORT.md)", "",
             "| 快照 | Gate@16 静动合计 | Gate@16 动态 | K=1 静动合计 |",
             "|---|---:|---:|---:|", *(row(name, *rank(name, screen)[:3]) for name in MILESTONES), ""]
    for mode in validation.MODES:
        lines.extend([f"### {mode}", "", validation.TABLE_HEADER])
        for name in (*CONTROLS, *MILESTONES):
            for count, label in validation.MODE_LABELS.items():
                lines.append(validation.table_row(f"{LABELS.get(name, name)} {label}", screen[mode, name, count]))
        lines.extend([*baseline_rows(mode, screen), ""])
    lines.extend(["## 1,000 题完整配对", "",
                  "100 个地形各 10 题，沿用 early continuation 的起终点、掩码与源规则。K=1 用 CUDA 随机源，Gate@16 用 CPU 随机源。"
                  "Forb 同时计入可见障碍和未知区域。布尔指标的分母是全部题，放行精度以 Found 为分母。"
                  "长度和 Peak κ 只统计返回路径。Query 为 RTX 2060 延迟，含源生成、前向、解码、曲率审计、适用的门控和结果回传。"
                  "输入准备和离线物理评分另计。", ""])
    for mode in validation.MODES:
        lines.extend([f"### {mode}", "", validation.TABLE_HEADER])
        for count, label in validation.MODE_LABELS.items():
            for name in (*CONTROLS, *names):
                lines.append(validation.table_row(f"{LABELS.get(name, name)} {label}", full[mode, name, count]))
        lines.append("")
    lines.extend(["### 按地形配对变化", "",
                  "差值为百分点，区间用 10,000 次地形配对 bootstrap 计算。980 题排除全部 20 道选模题，"
                  "保留 100 个地形。Strict 1.6 翻转顺序为失败转通过、通过转失败。", "",
                  "| 观测 | 采样 | 快照 | 对照 | 题数 | Δ Forb | Δ Stab | Δ Curv 1.6 | Δ Curv 2.1 | Δ Strict 1.6 | Δ Strict 2.1 | Strict 1.6 翻转 |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|", *paired, "",
                  "### 980 题放行精度及长尾配对区间", "",
                  "每次重采样后按各组实际放行数重算精度，按各组实际返回路径重算 Peak κ p95。"
                  "Query 包含端点不可用的 0 ms 记录。", "",
                  "| 观测 | 采样 | 快照 | 对照 | Δ 放行精度 1.6 pp | Δ 放行精度 2.1 pp | Δ Peak κ p95 m⁻¹ | Δ Query p95 ms |",
                  "|---|---|---|---|---:|---:|---:|---:|", *secondary, "",
                  "### 1,000 题曲率与延迟分位数", "",
                  "| 观测 | 采样 | 模型 | 返回路径 | Peak κ p50 | p95 | p99 | 最大 | Query p50 ms | p95 | p99 |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|", *distributions, "",
                  f"逐题记录、训练日志和快照保存在 `{RUN}/`。报告可用 `python -m "
                  "simulation.benchmarks.val_stage2_ablation.full_budget.evaluate_full` 重建。"
                  " [early continuation 报告](../continuation/REPORT.md) · "
                  "[续训配置](../../../../configs/train/stage2_forest_cf_curv_full.yaml) · [评测脚本](evaluate_full.py)", ""])
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    torch.set_num_threads(1)
    history = read_history()
    manifest = validation.read(validation.TASKS)
    if (Path(manifest["dataset"]), manifest["split"], manifest["mask_seed"], manifest["p_mask"]) != (
        validation.DATA, "val", validation.SEED, 1.,
    ):
        raise ValueError("Expected the frozen development task manifest")
    screen_keys = list(map(validation.key, manifest["tasks"]))
    full_keys = sorted(validation.validation_endpoints())
    if (len(set(screen_keys)) != 20 or not set(screen_keys) <= set(full_keys)
            or sorted(Counter(key[0] for key in full_keys).values()) != [10] * 100):
        raise ValueError("Expected 20 fixed screening tasks within 100 terrains of 10 validation tasks each")
    checkpoints = {"frozen": Path("data/releases/forest_stage2_main.pth"),
                   **{name: RUN / f"{name}.pth" for name in MILESTONES}}
    for name in MILESTONES:
        if load_checkpoint(checkpoints[name])["stage2_global_update"] != int(name.removeprefix("step_")):
            raise ValueError(f"Wrong update in {checkpoints[name]}")
    best_update = load_checkpoint(RUN / "stage2_best.pth")["stage2_global_update"]
    screen = validation.evaluate(screen_keys, tuple(checkpoints), "screen", run=RUN, checkpoints=checkpoints)
    selected = max(MILESTONES, key=lambda name: rank(name, screen))
    print(f"Selected {selected} by rank {rank(selected, screen)}", flush=True)
    names = tuple(dict.fromkeys(("step_10000", selected)))
    full = validation.evaluate(full_keys, ("frozen", *names), "full", run=RUN, checkpoints=checkpoints)
    screen.update(historical_results(screen_keys, "screen"))
    full.update(historical_results(full_keys, "full"))
    report(history, screen_keys, full_keys, screen, full, selected, names, best_update)


if __name__ == "__main__":
    main()
