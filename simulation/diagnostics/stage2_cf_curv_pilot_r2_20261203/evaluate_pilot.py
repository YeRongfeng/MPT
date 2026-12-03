"""Run the Stage 1-initialized Task 18A-v2 paired validation on CUDA."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from baselines.path_meanflow import load_path_meanflow
from path_meanflow.config import SAFETY_COST_CONFIG
from path_meanflow.inference.planner import _prepare_inputs
from simulation.diagnostics.stage2_cf_curv_pilot_20261203 import evaluate_pilot as pilot


HERE = Path(__file__).resolve().parent
RUN = Path("runs/stage2_cf_curv_pilot_r2")
PREVIOUS = Path("runs/stage2_cf_curv_pilot_r1")
MILESTONES = ("u2000", "u3000", "u4000", "u5000", "stage2_best")
CONTROLS = ("frozen", "18A u3000")
OBJECTIVES = "FSK"
VALIDITY_FIELDS = ("strict_valid_rate", "forbidden_ok_rate", "stability_ok_rate", "curvature_ok_rate")
REGRESSION_FIELDS = ("strict_to_invalid", "forbidden_regression", "stability_regression", "curvature_regression")


def markdown_row(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def training_rows(steps, label):
    for offset in range(0, len(steps), 1000):
        chunk = steps[offset:offset + 1000]
        alpha = " / ".join(f"{mean(row[f'alpha_{c}'] for row in chunk):.3f}" for c in OBJECTIVES)
        inactive = mean(row["raw_grad_norm_K"] <= 1e-12 for row in chunk)
        zero_weight = mean(row["alpha_K"] <= 1e-8 for row in chunk)
        costs = [" / ".join(f"{mean(row[f'{kind}_L_{c}'] for row in chunk):.4f}" for c in OBJECTIVES)
                 for kind in ("base", "cf")]
        yield markdown_row(label, f"{offset + 1}–{offset + len(chunk)}", alpha, f"{inactive:.1%}",
                           f"{zero_weight:.1%}", f"{mean(row['cf_placed_ratio'] for row in chunk):.1%}", *costs)


def validation_rows(validations):
    initial = validations[0]["validation"]
    for entry in validations:
        scores = entry["validation"]
        rates = [f"{scores[k]:.1%} ({100 * (scores[k] - initial[k]):+.1f})"
                 for k in ("safe_at_1", "safe_at_k", *VALIDITY_FIELDS)]
        regressions = [f"{scores[k + '_count']}/{scores[k + '_denominator']} ({scores[k + '_rate']:.1%})"
                       for k in REGRESSION_FIELDS]
        yield markdown_row(entry["update"], *rates, *regressions, "通过" if entry["admissible"] else "未通过")


def plot_validation(validations):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    updates = [entry["update"] for entry in validations]
    scores = [entry["validation"] for entry in validations]
    labels = ("Strict 1.6", "Forb", "Stab", "Curv 1.6")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True, layout="constrained")
    panels = (
        ("Task pass rate (%)", ("safe_at_1", "safe_at_k"), ("Safe@1", "Oracle Safe@16"), False),
        ("Proposal change from Stage 1 (pp)", VALIDITY_FIELDS, labels, True),
        ("Paired regression from Stage 1 (%)", tuple(f"{field}_rate" for field in REGRESSION_FIELDS), labels, False),
    )
    for ax, (title, fields, series, relative) in zip(axes, panels, strict=True):
        for field, name in zip(fields, series, strict=True):
            initial = scores[0][field] if relative else 0.0
            values = [100 * (score[field] - initial) for score in scores]
            ax.plot(updates, values, marker="o", markersize=3, label=name)
        ax.set(xlabel="SGD update", ylabel=title, xticks=updates[::2])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    axes[1].axhline(0, color="0.4", linewidth=0.8)
    axes[2].axhline(5, color="0.4", linewidth=0.8, linestyle="--")
    fig.savefig(HERE / "validation.png", dpi=160)
    plt.close(fig)


def baseline_rows(mode, screen):
    for name, relpath in (
        ("T-Hybrid Smooth（CPU）", f"baselines_batch2a_20261203/records/t_hybrid_astar_smooth_{mode}.json"),
        ("Neural A* Spline（CPU）", f"baselines_batch2a_20261203/records/neural_astar_spline_{mode}.json"),
        ("DDIM+Guidance K=1", f"baselines_batch2b_20261203/records/cuda_{mode}_06_spline_ddim_guidance.json"),
        ("DDIM+Guidance Gate@16", f"baselines_batch2b_20261203/records/cuda_{mode}_07_spline_ddim_guidance.json"),
    ):
        rows = pilot.reference(mode, HERE.parent / relpath, screen[mode, "frozen", 1])
        yield pilot.table_row(name, rows)


@torch.inference_mode()
def speed_at_curvature_peak(task, checkpoint):
    """Replay K=1 with its original CUDA source and audit the peak's tangent."""
    model, metadata, device = load_path_meanflow(str(checkpoint), "cuda")
    seed = pilot.SEED + task.path_id * 1_000_003
    image, start, goal, *_ = _prepare_inputs(
        model, metadata, device, task.visible_normals, task.mask, task.start, task.goal, seed, visible_only=False,
    )
    rng = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(1, model.num_edges, 2, generator=rng, device=device)
    state = model.sample_one_step(image, start, goal, source_noise=noise, return_state=True)
    geometry = model.evaluate_trajectory_state(state, start, goal)
    audit = model.audit_trajectory_state_curvature(state, start, goal)[0]
    controls = geometry["control_points"]
    first, _ = model.curvature_training_derivatives(controls, len(audit))
    first_600, _ = model.curvature_training_derivatives(controls, 600)
    speed = torch.linalg.vector_norm(first[0], dim=-1)
    peak_index = int(audit.argmax())
    return float(audit[peak_index]), float(speed[peak_index]), float(speed.min()), float(first_600.norm(dim=-1).min())


def tail_rows(full, names, checkpoints):
    summary, probes = [], []
    for mode in pilot.MODES:
        by_name = {name: {pilot.key(row): row for row in full[mode, name, 1] if row["found"]} for name in names}
        worst_keys = set()
        for name, tasks in by_name.items():
            worst = max(tasks, key=lambda key: tasks[key]["peak_curvature"])
            worst_keys.add(worst)
            peaks = np.array([row["peak_curvature"] for row in tasks.values()])
            p50, p95 = np.percentile(peaks, [50, 95])
            summary.append(markdown_row(mode, name, len(peaks), f"{p50:.2f}", f"{p95:.2f}",
                                        f"{peaks.max():.2f}", int((peaks >= 100).sum()),
                                        int((peaks >= 1000).sum()), f"`{worst[0]}/path_{worst[1]}`"))
        for task_key in sorted(worst_keys):
            task = pilot.task_for(task_key, mode)
            for name in names:
                row = by_name[name].get(task_key)
                if row is None:
                    values = ("—", "—", "—", "—")
                else:
                    peak, at_peak, minimum, minimum_600 = speed_at_curvature_peak(task, checkpoints[name])
                    if not np.isclose(peak, row["peak_curvature"], rtol=1e-4):
                        raise RuntimeError(f"K=1 replay disagrees for {mode}, {name}, {task_key}")
                    values = (f"{peak:.2f}", f"{at_peak:.4f}", f"{minimum:.4f}", f"{minimum_600:.4f}")
                probes.append(markdown_row(mode, f"`{task_key[0]}/path_{task_key[1]}`", name, *values))
    return summary, probes


def comparisons(screen_keys, full, selected):
    fields = ("forb_ok", "stab_ok", "curv_1p6_ok", pilot.STRICT)
    for mode in pilot.MODES:
        for count, mode_label in pilot.MODE_LABELS.items():
            new = full[mode, selected, count]
            for control in CONTROLS:
                old = full[mode, control, count]
                for excluded in (set(), set(screen_keys)):
                    changes = []
                    for field in fields:
                        gained, lost, delta, low, high = pilot.paired_delta(old, new, excluded, field=field)
                        changes.append(f"{delta:+.1f} [{low:+.1f}, {high:+.1f}]")
                    strict2 = sum(int(after["strict_2p1_ok"]) - int(before["strict_2p1_ok"])
                                  for before, after in zip(old, new, strict=True) if pilot.key(before) not in excluded)
                    n = len(old) - len(excluded)
                    latency = [np.percentile([row["query_time_ms"] for row in rows if pilot.key(row) not in excluded], 95)
                               for rows in (old, new)]
                    yield markdown_row(mode, mode_label, control, n, *changes, f"{gained} / {lost}",
                                       f"{strict2 / n * 100:+.1f}", f"{latency[0]:.2f} → {latency[1]:.2f}")


def report(history, run, checkpoints, updates, screen_keys, screen, full, selected):
    selected_validation = next(row for row in history["validation"] if row["update"] == updates[selected])
    all_arms = (*CONTROLS, selected)
    summaries, probes = tail_rows(full, all_arms, checkpoints)
    gate_deltas = [pilot.paired_delta(full[mode, "frozen", 16], full[mode, selected, 16])[2]
                   for mode in pilot.MODES]
    dynamic = full["dynamic_partial", selected, 1]
    _, _, forb_delta, forb_low, forb_high = pilot.paired_delta(
        full["dynamic_partial", "frozen", 1], dynamic, field="forb_ok",
    )
    curvature_max = [max(row["peak_curvature"] for row in full[mode, selected, 1] if row["found"])
                     for mode in pilot.MODES]
    best_status = ("保留 Stage 1 初始权重" if updates["stage2_best"] == 0 else
                   f"更新至第 {updates['stage2_best']:,} 步")
    plot_validation(history["validation"])
    lines = ["# Task 18A-v2 · Stage 2 开发集试跑", "",
             f"从冻结的 Stage 1 权重完成 5,000 次更新。20 题筛选选出 **{selected}（第 {updates[selected]:,} 步）**。"
             f"相对冻结主权重，1,000 题的 Gate@16 Strict 1.6 在静态和动态观测下分别变化 "
             f"**{gate_deltas[0]:+.1f} / {gate_deltas[1]:+.1f} 个百分点**。"
             f"该快照在训练内的防回退门控{'通过' if selected_validation['admissible'] else '未通过'}。"
             f"`stage2_best` {best_status}。", "",
             f"动态 K=1 的 Forb 变化为 **{forb_delta:+.1f} 个百分点**，地形配对区间为 "
             f"[{forb_low:+.1f}, {forb_high:+.1f}]。静态和动态的 K=1 曲率峰值仍分别达到 "
             f"**{curvature_max[0]:,.0f} / {curvature_max[1]:,.0f} m⁻¹**。", "",
             "训练和评测只读取 `forest_20m_pcseg/{train,val}`。`frozen` 指 `forest_stage2_main`。"
             "本轮同时更换了训练起点、曲率损失和放障选路。"
             "与 18A 的差值衡量整套变化。", "",
             "每步使用 2 个基准 context，配对后以同批 16 条轨迹计算 F/S/K。"
             "优先从车辆可通行的基准轨迹中随机选一条放障，无安全轨迹时使用最小净空最大的轨迹。"
             "曲率训练阈值为 1.40 m⁻¹，采用 ReLU，在 600 点上聚合超过阈值的曲率和低速项。"
             "200 点短线段项继续单独计入。评测沿用 Task 18A 的 1-NFE、1.60/2.10 m⁻¹ 硬阈值、"
             "598 点 Visible Gate 掩码检查和 1,001 点解析曲率审计。", "",
             "## 训练日志与 100 题固定验证", "",
             "损失为每步基准或反事实组的未加权损失均值。K 退出 active 指原始梯度范数 ≤ 1e-12，"
             "α_K 为零还包括有梯度但 MGDA 最后给零权重的情况，表中后者用 ≤ 1e-8 统计。"
             "ReLU 在单条轨迹上归零后，同批其余轨迹仍可让 K 保持 active。"
             "命中表示成功沿选中的基准轨迹放置阻塞障。", "",
             "| 试跑 | 更新 | α_F / α_S / α_K | K 退出 active | α_K 为零 | 命中 | 基准 F / S / K | 反事实 F / S / K |",
             "|---|---:|---:|---:|---:|---:|---:|---:|",
             *training_rows(pilot.read(PREVIOUS / "history.json")["steps"], "18A"),
             *training_rows(history["steps"], "18A-v2"), "",
             "训练内固定使用动态观测，每题 16 个源。括号内是相对更新 0 的百分点变化。"
             "Safe@1 统计第一个候选，Oracle Safe@16 统计至少一个物理通过的候选。"
             "四项回退分别以 Stage 1 中原来通过该项的候选数为分母，均须 ≤ 5%。", "",
             "![固定动态观测验证的任务通过率、提案通过率变化与配对回退率](validation.png)", "",
             "| 更新 | Safe@1 | Oracle Safe@16 | Strict | Forb | Stab | Curv 1.6 | Strict 回退 | Forb 回退 | Stab 回退 | Curv 回退 | 准入 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
             *validation_rows(history["validation"]), "",
             "## 20 题同题筛选", "",
             "沿用 Task 18A 的固定清单和排序规则。先比较两种观测的 Gate@16 Strict 1.6 合计，"
             "平局依次比较动态 Gate@16、两种观测的 K=1 合计和较早更新。更新为 0 的训练内快照只作参照。"
             "布尔列以全部任务为分母，放行精度以 Found 为分母，长度和峰值曲率只统计返回路径。"
             "T-Hybrid Smooth 和 Neural A* 复用 Batch 2A 的 CPU 逐题记录。DDIM 复用 Batch 2B 的 RTX 2060 记录。"
             "复用前校验两种观测下的逐题起终点和观测元数据。"
             " [Batch 2A](../baselines_batch2a_20261203/REPORT.md) · [Batch 2B](../baselines_batch2b_20261203/REPORT.md)", ""]
    for mode in pilot.MODES:
        lines.extend([f"### {mode}", "", pilot.TABLE_HEADER])
        for name in checkpoints:
            label = f"stage2_best（u{updates[name]}）" if name == "stage2_best" else name
            for count in pilot.METHODS:
                lines.append(pilot.table_row(f"{label} {pilot.MODE_LABELS[count]}", screen[mode, name, count]))
        lines.extend([*baseline_rows(mode, screen), ""])
    lines.extend(["## 1,000 题完整配对", "",
                  "100 个地形各 10 题。900 题使用 Batch 2A 的开发集起终点，每个地形的 `path_0` 使用地图记录的起终点。"
                  "每个模式内三组使用相同的任务、掩码和源规则。K=1 使用 CUDA 随机源，Gate@16 使用 CPU 随机源。"
                  "Forb 同时计入可见障碍和未知区域。Query 以 RTX 2060 计时，输入准备和物理离线评分另计。", ""])
    for mode in pilot.MODES:
        lines.extend([f"### {mode}", "", pilot.TABLE_HEADER])
        for count in pilot.METHODS:
            for name in all_arms:
                lines.append(pilot.table_row(f"{name} {pilot.MODE_LABELS[count]}", full[mode, name, count]))
        lines.append("")
    lines.extend(["### 逐题配对变化", "",
                  "变化量均为百分点，方括号内为以地形为单位重采样 10,000 次得到的探索性 95% 区间。"
                  "980 题行排除 20 道选模题。Strict 翻转列依次为失败转通过、通过转失败。", "",
                  "| 模式 | 采样 | 对照 | 题数 | Δ Forb | Δ Stab | Δ Curv 1.6 | Δ Strict 1.6 | Strict 1.6 翻转 | Δ Strict 2.1 | Query p95 ms 对照→本轮 |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                  *comparisons(screen_keys, full, selected), "",
                  "### K=1 曲率长尾与低速点", "",
                  "Peak κ 以 m⁻¹ 计。沿用离线评分的 1,001 点曲率峰值，按实际返回路径计算分位数。", "",
                  "| 模式 | 模型 | 有路径 | Peak κ 中位数 | p95 | 最大值 | ≥100 | ≥1,000 | 最坏任务 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|", *summaries, "",
                  "在三组各自峰值最大的任务上，用相同 K=1 源复算三组。"
                  "速度为归一化样条参数的导数范数，单位为 m。"
                  f"600 点训练网格的低速阈值为 {599 * SAFETY_COST_CONFIG.curvature_min_segment_meters:.3f} m。"
                  "峰位置取自 1,001 点审计网格。", "",
                  "| 模式 | 任务 | 模型 | Peak κ | 峰位置速度 | 1,001 点最低速度 | 600 点最低速度 |",
                  "|---|---|---|---:|---:|---:|---:|", *probes, "",
                  f"逐题记录、训练历史和快照位于 `{run}/`。"
                  "里程碑快照保留优化器、数据和源随机状态、配对 RNG、epoch 内批次位置及 Stage 1 配对验证基准。"
                  "报告的重建入口为 `python -m simulation.diagnostics.stage2_cf_curv_pilot_r2_20261203.evaluate_pilot`。"
                  " [试跑配置](../../../configs/train/stage2_forest_cf_curv_pilot_r2.yaml) · [评测脚本](evaluate_pilot.py)", ""])
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    run = parser.parse_args().run
    torch.set_num_threads(1)
    history = pilot.read(run / "history.json")
    if [row["update"] for row in history["steps"]] != list(range(1, 5001)):
        raise ValueError("The 5,000-update pilot has not completed")
    manifest = pilot.read(pilot.TASKS)
    if (Path(manifest["dataset"]), manifest["split"], manifest["mask_seed"], manifest["p_mask"]) != (
        pilot.DATA, "val", pilot.SEED, 1.,
    ):
        raise ValueError("Expected the Batch 2A development task manifest")
    screen_keys = list(map(pilot.key, manifest["tasks"]))
    full_keys = sorted(pilot.validation_endpoints())
    if len(set(screen_keys)) != 20 or len(full_keys) != 1000 or not set(screen_keys) <= set(full_keys):
        raise ValueError("Expected 20 fixed screening tasks within the 1,000-task validation split")

    checkpoints = {"frozen": pilot.CHECKPOINTS["frozen"], "18A u3000": PREVIOUS / "u3000.pth",
                   **{name: run / f"{name}.pth" for name in MILESTONES}}
    updates = {name: pilot.update_for(name, checkpoints) for name in checkpoints}
    screen = pilot.evaluate(screen_keys, tuple(checkpoints), "screen", run=run, checkpoints=checkpoints)

    def rank(name):
        gate = [sum(row[pilot.STRICT] for row in screen[mode, name, 16]) for mode in pilot.MODES]
        single = sum(row[pilot.STRICT] for mode in pilot.MODES for row in screen[mode, name, 1])
        return sum(gate), gate[1], single, -updates[name]

    selected = max((name for name in MILESTONES if updates[name] > 0), key=rank)
    print(f"Selected {selected} at update {updates[selected]}", flush=True)
    full = pilot.evaluate(full_keys, (*CONTROLS, selected), "full", run=run, checkpoints=checkpoints)
    report(history, run, checkpoints, updates, screen_keys, screen, full, selected)


if __name__ == "__main__":
    main()
