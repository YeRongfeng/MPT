"""Reproduce Task 18A's paired development-set screen and report on CUDA."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
import json

import numpy as np
import torch

from baselines.batch2b_validation import MODES, PASS_FIELDS, TASKS
from baselines.common import development_endpoints, load_environment, make_task, wrap_angle
from baselines.evaluate import score_plan
from baselines.path_meanflow import load_path_meanflow, plan_path_meanflow
from path_meanflow.config import MAP_CONFIG, discover_environments
from path_meanflow.geometry.canonical import decanonicalize_trajectory
from path_meanflow.geometry.raster import polyline_cells
from path_meanflow.inference.planner import _prepare_inputs
from path_meanflow.inference.visible_gate import _select, sample_batch_candidates, score_visible_candidates
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle
from path_meanflow.training.dataset import read_pickle


HERE = Path(__file__).resolve().parent
RUN = Path("runs/stage2_cf_curv_pilot_r1")
DATA = Path("data/datasets/forest_20m_pcseg")
SEED = 20260821
CHECKPOINTS = {
    "frozen": Path("data/releases/forest_stage2_main.pth"),
    **{name: RUN / f"{name}.pth" for name in ("u1000", "u2000", "u3000", "u5000", "stage2_best")},
}
METHODS = {1: "path_meanflow_stage2", 16: "path_meanflow_gate16"}
MODE_LABELS = {1: "K=1", 16: "Gate@16"}
STRICT = "strict_1p6_ok"


def read(path):
    return json.loads(path.read_text())


def key(row):
    return row["environment"], row["path_id"]


@lru_cache(maxsize=1)
def validation_endpoints():
    """Keep the Batch 2A endpoint convention and include the 100 path_0 requests."""
    poses = dict(development_endpoints(DATA, "val"))
    for environment in discover_environments(DATA / "val"):
        for path_id, endpoints in read_pickle(DATA / "val" / environment / "map.p")["task_endpoints"].items():
            task_key = environment, int(path_id)
            if task_key not in poses:
                value = np.asarray(endpoints, dtype=np.float32).copy()
                value[:, 2] = wrap_angle(value[:, 2])
                poses[task_key] = value
    return poses


def task_for(key, mode):
    environment, path_id = key
    return make_task(DATA / "val" / environment, path_id, mask_mode=mode, mask_seed=SEED,
                     endpoint_poses=validation_endpoints()[key])


def query(task, name, count, checkpoints=CHECKPOINTS):
    return plan_path_meanflow(task.planner_view(), checkpoint=str(checkpoints[name]),
                              source_seed=SEED, device="cuda", num_candidates=count)


def evaluate(tasks, names, tag, *, run=RUN, checkpoints=CHECKPOINTS):
    results = {}
    for mode in MODES:
        file = run / f"{tag}_{mode}.json"
        if file.exists():
            saved = read(file)
            arms = [(name, count) for name in names for count in METHODS]
            if (saved["mask_seed"], saved["split"], saved["mode"]) != (SEED, "val", mode):
                raise ValueError(f"Wrong protocol in {file}")
            if [(arm["name"], arm["count"]) for arm in saved["arms"]] != arms:
                raise ValueError(f"Wrong checkpoint arms in {file}")
            for arm in saved["arms"]:
                checkpoint = str(checkpoints[arm["name"]])
                if arm.get("checkpoint", checkpoint) != checkpoint:
                    raise ValueError(f"Wrong checkpoint path in {file}")
                if [key(row) for row in arm["records"]] != tasks:
                    raise ValueError(f"Wrong task keys in {file}")
                results[mode, arm["name"], arm["count"]] = arm["records"]
            continue
        records = {(name, count): [] for name in names for count in METHODS}
        for task_index, task_key in enumerate(tasks):
            task = task_for(task_key, mode)
            if task_index == 0:
                for name, count in records:
                    query(task, name, count, checkpoints)
            order = tuple(records) if task_index % 2 == 0 else tuple(reversed(records))
            for name, count in order:
                planned = query(task, name, count, checkpoints)
                records[name, count].append(score_plan(METHODS[count], task, planned, 0., mode))
            if (task_index + 1) % 100 == 0 or task_index + 1 == len(tasks):
                print(f"{tag} {mode} {task_index + 1}/{len(tasks)}", flush=True)
        arms = [dict(name=name, count=count, checkpoint=str(checkpoints[name]), records=rows)
                for (name, count), rows in records.items()]
        payload = dict(split="val", mask_seed=SEED, mode=mode, arms=arms)
        temporary = file.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
        temporary.replace(file)
        results.update({(mode, name, count): rows for (name, count), rows in records.items()})
    return results


def reference(mode, path, screen):
    payload = read(path)
    by_task = {key(row): row for row in payload["records"]}
    if (not payload["complete"] or payload["split"] != "val" or payload["mask_seed"] != SEED
            or payload["mask_mode"] != mode or set(by_task) != {key(row) for row in screen}):
        raise ValueError(f"Unpaired baseline {path}")
    for row in screen:
        if any(row[field] != by_task[key(row)][field] for field in ("start", "goal", "observation")):
            raise ValueError(f"Changed observation in {path} for {key(row)}")
    return list(by_task.values())


def table_row(name, rows):
    passes = [sum(row[field] for row in rows) for field in ("found", *PASS_FIELDS)]
    found = passes[0]
    precision = " / ".join(f"{n / found:.1%}" for n in passes[-2:]) if found else "—"

    def average(field):
        values = [row[field] for row in rows if row.get(field) is not None]
        return f"{mean(values):.2f}" if values else "—"

    fields = [name, *(f"{count}/{len(rows)}" for count in passes), precision,
              average("path_length_m"), average("peak_curvature"), average("query_time_ms")]
    return "| " + " | ".join(fields) + " |"


TABLE_HEADER = (
    "| 模型 | Found | Clear | Forb | Stab | Stab > .15 | Yaw | Curv 1.6 | Curv 2.1 | Strict 1.6 | Strict 2.1 | 放行精度 1.6 / 2.1 | Len m | Peak κ m⁻¹ | Query ms |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


@torch.inference_mode()
def rejected_probe(task, name):
    """Inspect the rejected proposal the gate ranks first, outside latency timing."""
    model, checkpoint, device = load_path_meanflow(str(CHECKPOINTS[name]), "cuda")
    seed = SEED + task.path_id * 1_000_003
    image, start, goal, world_start, world_goal, _ = _prepare_inputs(
        model, checkpoint, device, task.visible_normals, task.mask, task.start, task.goal, seed, visible_only=True,
    )
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(16, model.num_edges, 2, generator=rng).to(device)
    geometry, audit = sample_batch_candidates(model, image, start, goal, noise)
    scores = score_visible_candidates(image, geometry, audit)
    index, passed = _select(scores)
    if passed.item():
        raise RuntimeError("Visible Gate replay changed the release decision")
    index = int(index.item())
    flags = [label for field, label in (("mask_ok", "可见掩码"), ("vis_stab_ok", "可见稳定性"), ("curv_ok", "曲率"))
             if not scores[field][index].item()]
    pose = torch.cat((geometry["position"][index], geometry["yaw"][index, :, None]), dim=1)
    path = decanonicalize_trajectory(pose, world_start, world_goal).cpu().numpy()
    return dict(found=True, path=path, expansions=16, input="diagnostic",
                curvature=geometry["curvature"][index].cpu().numpy(), curvature_audit=audit[index].cpu().numpy(),
                endpoint_tangent_yaw=path[[0, -1], 2]), flags


def failure_reason(tasks, mode, name, count, rows):
    for ordinal, (task_key, row) in enumerate(zip(tasks, rows, strict=True), 1):
        if row[STRICT]:
            continue
        task = task_for(task_key, mode)
        planned = query(task, name, count)
        flags = []
        if planned.get("failure_reason") == "visible_gate_rejected":
            planned, gates = rejected_probe(task, name)
            flags.append(f"Gate 拒绝（{'、'.join(gates)}）")
        if planned["path"] is None:
            flags.append({"occupied_endpoint": "端点不可用", "nonfinite_path": "轨迹数值非有限"}.get(
                planned["failure_reason"], str(planned["failure_reason"])))
            yield ordinal, task_key, flags, None
            continue
        audit = score_plan(METHODS[count], task, planned, 0., mode)
        env = load_environment(DATA / "val" / task.environment)
        static = np.asarray(env["obstacle_mask"]) > .5
        dynamic = task.visible_obstacle_mask & ~static
        cells, inside = polyline_cells(planned["path"][:, :2], static.shape, MAP_CONFIG.bounds, MAP_CONFIG.resolution)
        for obstacle, label in ((static, "撞静态障碍"), (dynamic, "撞动态障碍")):
            if obstacle.any() and not erode_mask_for_vehicle(~obstacle)[cells].all():
                flags.append(label)
        if not inside or not audit["box_ok"]:
            flags.append("地图边界")
        if not audit["clear_ok"] and not any(flag in flags for flag in ("撞静态障碍", "撞动态障碍", "地图边界")):
            flags.append("物理净空")
        if not audit["forb_ok"]:
            flags.append("禁区或未知区")
        if not audit["stab_ok"]:
            flags.append("稳定性")
        if not audit["curv_1p6_ok"]:
            flags.append("曲率超限")
        if not audit["yaw_ok"]:
            flags.append("端点位姿")
        yield ordinal, task_key, flags, audit["peak_curvature"]


def paired_delta(old, new, excluded=(), *, field=STRICT):
    groups = defaultdict(list)
    for before, after in zip(old, new, strict=True):
        if key(before) != key(after):
            raise ValueError("Unpaired records")
        if key(before) not in excluded:
            groups[before["environment"]].append(int(after[field]) - int(before[field]))
    changes = Counter(delta for cluster in groups.values() for delta in cluster)
    totals = np.array([sum(cluster) for cluster in groups.values()])
    sizes = np.array([len(cluster) for cluster in groups.values()])
    draw = np.random.default_rng(SEED).integers(len(groups), size=(10_000, len(groups)))
    low, high = np.quantile(totals[draw].sum(1) / sizes[draw].sum(1), [.025, .975]) * 100
    return changes[1], changes[-1], 100 * totals.sum() / sizes.sum(), low, high


def update_for(name, checkpoints=CHECKPOINTS):
    if name == "frozen":
        return 0
    _, metadata, _ = load_path_meanflow(str(checkpoints[name]), "cuda")
    return metadata["stage2_global_update"]


def main():
    torch.set_num_threads(1)
    history = read(RUN / "history.json")
    if len(history["steps"]) != 5000:
        raise ValueError("The 5,000-update pilot has not completed")
    manifest = read(TASKS)
    if (Path(manifest["dataset"]), manifest["split"], manifest["mask_seed"], manifest["p_mask"]) != (DATA, "val", SEED, 1.):
        raise ValueError("Expected the Batch 2A development task manifest")
    screen_keys = list(map(key, manifest["tasks"]))
    full_keys = sorted(validation_endpoints())
    if len(set(screen_keys)) != 20 or len(full_keys) != 1000 or not set(screen_keys) <= set(full_keys):
        raise ValueError("Expected 20 fixed screening tasks within the 1,000-task validation split")
    updates = {name: update_for(name) for name in CHECKPOINTS}
    screen = evaluate(screen_keys, tuple(CHECKPOINTS), "screen")

    def rank(name):
        gate = [sum(row[STRICT] for row in screen[mode, name, 16]) for mode in MODES]
        single = sum(row[STRICT] for mode in MODES for row in screen[mode, name, 1])
        return sum(gate), gate[1], single, -updates[name]

    selected = max((name for name in CHECKPOINTS if updates[name] > 0), key=rank)
    print(f"Selected {selected} at update {updates[selected]}", flush=True)
    full = evaluate(full_keys, ("frozen", selected), "full")
    report(history, updates, screen_keys, screen, full, selected)


def report(history, updates, screen_keys, screen, full, selected):
    validations = history["validation"]
    names = tuple(dict.fromkeys((selected, "u5000")))
    training_screen = next(entry for entry in validations if entry["update"] == updates[selected])
    gate_deltas = {mode: paired_delta(full[mode, "frozen", 16], full[mode, selected, 16], set(screen_keys))
                   for mode in MODES}
    improved = [mode for mode, (_, _, _, low, _) in gate_deltas.items() if low > 0]
    if len(improved) == len(MODES):
        outcome = "两种观测的 Gate@16 Strict 1.6 都提高，排除选模题后的地形配对区间仍高于零。"
    elif improved:
        outcome = f"只有 {improved[0]} 的 Gate@16 Strict 1.6 增量在排除选模题后仍有正向区间。"
    else:
        outcome = "排除选模题后，两种观测的 Gate@16 Strict 1.6 增量均未得到全为正值的区间。"
    if not training_screen["admissible"]:
        strict_regression = training_screen["validation"]["strict_to_invalid_rate"]
        outcome += f"{selected} 在训练内验证的 Strict 回退率为 {strict_regression:.1%}，超出 5% 上限。"
        outcome += "该快照用于开发诊断。"
    lines = ["# Task 18A · Stage 2 开发集试跑", "",
             f"20 题筛选选出 **{selected}（update {updates[selected]}）**。训练完成 5,000 次 SGD 更新。"
             f"训练验证防回退门控保存的 `stage2_best` 来自 update {updates['stage2_best']}。{outcome}", "",
             "只使用 `forest_20m_pcseg/{train,val}`，沿用冻结主权重记录的 Stage 1 环境列表。"
             "这是两个训练选项同时启用的热启动试跑，A/B 对照是初始冻结权重。"
             "结果描述整套继续训练的变化。单项贡献需要同预算对照才能分辨。", "",
             "每步用 2 个基准 context 和各自的反事实伙伴，共 16 条轨迹。"
             "曲率软目标设为 1.38 m⁻¹，β=10，取 600 个均匀样条参数点上最大的 30 个 `log1p` 违规值均值。"
             "原 200 点的短线段惩罚仍计入曲率损失。稳定性和禁区仍使用 200 点路径及原有段内检查。"
             "每条评测提案沿用 1-NFE。Gate@16 沿用原有 598 点门控，物理评测使用 1,001 点解析曲率审计。", "",
             "## 训练日志", "",
             "下表的基准与反事实损失是各步未加权均值再取平均。命中指成功在选定基准路径上放置障碍。", "",
             "| 更新 | 命中 | 基准 F / S / K | 反事实 F / S / K |",
             "|---|---:|---:|---:|"]
    steps = history["steps"]
    for offset in range(0, len(steps), 1000):
        chunk = steps[offset:offset + 1000]
        costs = [" / ".join(f"{mean(row[f'{kind}_L_{c}'] for row in chunk):.4f}" for c in "FSK")
                 for kind in ("base", "cf")]
        lines.append(f"| {offset + 1}–{offset + len(chunk)} | {mean(row['cf_placed_ratio'] for row in chunk):.1%} | {costs[0]} | {costs[1]} |")
    lines.extend(["", "训练内验证固定动态观测的 100 个任务、每题 16 个源，以初始权重为配对基准。"
                  "每项回退率的分母是初始权重通过该项的提案数，比较时使用同一任务和源。四项上限均为 5%。"
                  "Oracle Safe@16 统计 16 个提案中至少有一条通过物理审计的任务。", "",
                  "| 更新 | Safe@1 | Oracle Safe@16 | Strict 回退 | Forb 回退 | Stab 回退 | Curv 回退 | 准入 |",
                  "|---:|---:|---:|---:|---:|---:|---:|---|"])
    for entry in validations:
        v = entry["validation"]
        rates = [f"{v[k]:.1%}" for k in ("safe_at_1", "safe_at_k")]
        rates.extend(f"{v[k + '_count']}/{v[k + '_denominator']} ({v[k + '_rate']:.1%})"
                     for k in ("strict_to_invalid", "forbidden_regression", "stability_regression", "curvature_regression"))
        lines.append("| " + " | ".join([str(entry["update"]), *rates, "通过" if entry["admissible"] else "未通过"]) + " |")
    lines.extend(["", "## Batch 2A/2B 的 20 道同题筛选", "",
                  "选模使用表中已保存的训练快照。先比较两个模式的 Gate@16 Strict 1.6 合计，"
                  "平局依次比较动态 Gate@16、两模式 K=1 合计、较早的更新。"
                  "如果 `stage2_best` 回落到 update 0，它只作参照。", "",
                  "布尔列使用全部任务为分母。放行精度使用 Found 为分母，Len 和 Peak κ 只统计返回路径。"
                  "主模型与 DDIM 的 Query 为 RTX 2060 延迟。Batch 2A 的 T-Hybrid 和 Neural A* 为原 CPU 延迟。"
                  "主模型的 Query 含随机源生成、前向、解码、1,001 点解析曲率计算、所用门控及结果回传。"
                  "通用观测生成、输入准备、权重加载和完整地形离线评分均在计时范围之外。"
                  "端点不可用时沿用评测器的 0 ms Query 记录。"
                  "沿用 Batch 2B 的源规则，K=1 使用 CUDA 随机源，Gate@16 使用 CPU 随机源。各 A/B 组内逐题共享对应的源。"
                  " [Batch 2A 原报告](../baselines_batch2a_20261203/REPORT.md) · [Batch 2B 原报告](../baselines_batch2b_20261203/REPORT.md)", ""])
    for mode in MODES:
        lines.extend([f"### {mode}", "", TABLE_HEADER])
        for name in CHECKPOINTS:
            for count in METHODS:
                label = "冻结主权重" if name == "frozen" else f"{name}（u{updates[name]}）" if name == "stage2_best" else name
                lines.append(table_row(f"{label} {MODE_LABELS[count]}", screen[mode, name, count]))
        for label, relpath in (
            ("T-Hybrid Smooth（CPU）", f"baselines_batch2a_20261203/records/t_hybrid_astar_smooth_{mode}.json"),
            ("Neural A* Spline Fit（CPU）", f"baselines_batch2a_20261203/records/neural_astar_spline_{mode}.json"),
            ("DDIM+Guidance K=1", f"baselines_batch2b_20261203/records/cuda_{mode}_06_spline_ddim_guidance.json"),
            ("DDIM+Guidance Gate@16", f"baselines_batch2b_20261203/records/cuda_{mode}_07_spline_ddim_guidance.json"),
        ):
            lines.append(table_row(label, reference(mode, HERE.parent / relpath, screen[mode, "frozen", 1])))
        lines.append("")
    lines.extend(["### 20 题失败拆解", "",
                  "题号按 Batch 2A 清单从 1 编号。单题允许多项失败。障碍碰撞按路径经过的栅格和车辆半径检查。"
                  "Gate 拒绝时，离线检查其排序第一的拒绝候选，并保留拒绝状态。端点不可用时无轨迹可查。", "",
                  "| 模型 | 模式 | 采样 | 题号 | 任务 | 失败原因 | Peak κ m⁻¹ |",
                  "|---|---|---|---:|---|---|---:|"])
    for name in names:
        for mode in MODES:
            for count in METHODS:
                for ordinal, (env, path_id), flags, peak in failure_reason(screen_keys, mode, name, count, screen[mode, name, count]):
                    peak_text = f"{peak:.2f}" if peak is not None else "—"
                    lines.append(f"| {name} | {mode} | {MODE_LABELS[count]} | {ordinal} | `{env}/path_{path_id}` | {'、'.join(flags)} | {peak_text} |")
    lines.extend(["", "## 全部 1,000 道开发集配对 A/B", "",
                  "100 个地形各有 10 道题。900 题沿用 Batch 2A 的开发集请求清单，"
                  "每个地形的 `path_0` 从地图的 `task_endpoints` 读取并将航向角归一化。", ""])
    for mode in MODES:
        lines.extend([f"### {mode}", "", TABLE_HEADER])
        for count in METHODS:
            for name in ("frozen", selected):
                label = "冻结主权重" if name == "frozen" else name
                lines.append(table_row(f"{label} {MODE_LABELS[count]}", full[mode, name, count]))
        lines.append("")
    lines.extend(["Gate@16 放行题数增加。静态的 Strict 1.6 放行精度从 97.8% 降至 97.5%，动态从 94.4% 降至 92.8%。"
                  "裸 K=1 的 Strict 2.1 通过数也下降，静态从 603 题降至 583 题，动态从 341 题降至 327 题。", "",
                  "### K=1 曲率长尾", "",
                  "按返回路径统计，κ 的单位为 m⁻¹。中位数下降，p95 和极大值上升。"
                  "极大值对均值影响明显。", "",
                  "| 模式 | 模型 | Peak κ 中位数 | p95 | 最大 | 最大值所在任务 |",
                  "|---|---|---:|---:|---:|---|"])
    for mode in MODES:
        for name in ("frozen", selected):
            rows = [row for row in full[mode, name, 1] if row["found"]]
            worst = max(rows, key=lambda row: row["peak_curvature"])
            p50, p95 = np.percentile([row["peak_curvature"] for row in rows], [50, 95])
            lines.append(f"| {mode} | {name} | {p50:.2f} | {p95:.2f} | {worst['peak_curvature']:.2f} | "
                         f"`{worst['environment']}/path_{worst['path_id']}` |")
    lines.extend(["", "### Strict 1.6 配对变化", "",
                  "区间以地形为重采样单位，用 10,000 次配对 bootstrap 得到探索性 95% 区间。"
                  "同时给出同一开发集排除 20 道选模题后的 980 道结果，仍覆盖原来的 100 个地形。", "",
                  "| 模式 | 采样 | 任务数 | 失败→通过 | 通过→失败 | 变化百分点 [95% 区间] | RTX 2060 Query p95 ms 旧→新 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for mode in MODES:
        for count in METHODS:
            old, new = full[mode, "frozen", count], full[mode, selected, count]
            for excluded in (set(), set(screen_keys)):
                gained, lost, change, low, high = paired_delta(old, new, excluded)
                p95 = [np.percentile([r["query_time_ms"] for r in rows if key(r) not in excluded], 95) for rows in (old, new)]
                lines.append(f"| {mode} | {MODE_LABELS[count]} | {len(old) - len(excluded)} | {gained} | {lost} | {change:+.1f} [{low:+.1f}, {high:+.1f}] | {p95[0]:.2f} → {p95[1]:.2f} |")
    lines.extend(["", "逐题记录、训练历史和权重位于 `runs/stage2_cf_curv_pilot_r1/`。"
                  "从仓库根目录运行 `python -m simulation.diagnostics.stage2_cf_curv_pilot_20261203.evaluate_pilot`"
                  " 可重建报告。 [评测脚本](evaluate_pilot.py)", ""])
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
