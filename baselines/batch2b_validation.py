"""Run and report the controlled neural baseline comparison on frozen val tasks."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean
from types import SimpleNamespace

import torch

from baselines.common import development_endpoints
from baselines.evaluate import _write_evaluation_payload, run_method
from baselines.neural_baselines import CHECKPOINT_DIR, METHODS
from baselines.train_neural_baselines import STAGE1_WEIGHTS, WORK
from path_meanflow.training.stage2_validation import validation_key

DIAGNOSTICS = Path("simulation/diagnostics")
TASKS = DIAGNOSTICS / "baselines_batch2a_20261203/tasks.json"
DEST = DIAGNOSTICS / "baselines_batch2b_20261203"
MODES = ("static_partial", "dynamic_partial")
DEVICES = ("cpu", "cuda")
ETAS = (0.0, 0.01, 0.03, 0.1, 0.3)
DDIM = "spline_ddim_guidance"
DET = "det_spline_reg"
PMF_CHECKPOINT = Path("data/releases/forest_stage2_main.pth")
ARMS = (
    (DET, "Det spline S1", 1, CHECKPOINT_DIR / STAGE1_WEIGHTS[DET]),
    (DET, "Det spline S2 u10000", 1, CHECKPOINT_DIR / METHODS[DET][1]),
    ("cfm_ode_nfe1", "CFM Euler NFE=1 K=1", 1, None),
    ("cfm_ode_nfe1", "CFM Euler NFE=1 Gate@16", 16, None),
    ("cfm_ode_nfe20", "CFM Euler NFE=20 K=1", 1, None),
    ("cfm_ode_nfe20", "CFM Euler NFE=20 Gate@16", 16, None),
    (DDIM, "DDIM NFE=20 K=1", 1, None),
    (DDIM, "DDIM NFE=20 Gate@16", 16, None),
    ("path_meanflow_stage2", "Path MeanFlow K=1", 1, PMF_CHECKPOINT),
    ("path_meanflow_gate16", "Path MeanFlow Gate@16", 16, PMF_CHECKPOINT),
)
PASS_FIELDS = (
    "clear_ok", "forb_ok", "stab_ok", "stab_margin_015_ok", "yaw_ok",
    "curv_1p6_ok", "curv_2p1_ok", "strict_1p6_ok", "strict_2p1_ok",
)


def read_json(path):
    return json.loads(path.read_text())


def task_keys(tasks):
    return {(entry["environment"], entry["path_id"]) for entry in tasks}


def evaluate(task_file, path, method, mode, device, *, count=1, eta=None, checkpoint=None):
    manifest = read_json(task_file)
    args = SimpleNamespace(
        method=method, device=device, num_candidates=count, guidance_step=eta,
        mask_mode=mode, dataFolder=manifest["dataset"], split=manifest["split"],
        task_manifest=task_file, stability_map_root=None, checkpoint=checkpoint,
        environments=-1, paths_per_env=-1, environment_list_checkpoint=None,
        p_mask=manifest["p_mask"], mask_seed=manifest["mask_seed"], resume=True,
        checkpoint_every=1,
    )
    result = run_method(args, progress_output=path)
    if not result["complete"] or task_keys(result["records"]) != task_keys(manifest["tasks"]):
        raise RuntimeError(f"Incomplete validation for {path}")
    _write_evaluation_payload(path, result)
    return result


def tune_ddim():
    reference = read_json(TASKS)
    endpoints = development_endpoints(Path(reference["dataset"]), "val")
    held_out = {row["environment"] for row in reference["tasks"]}
    available = sorted({env for env, _ in endpoints if env not in held_out})
    rng = random.Random(20261203)
    selected = [
        (env, rng.choice(sorted(key[1] for key in endpoints if key[0] == env)))
        for env in rng.sample(available, 6)
    ]
    tuning = WORK / "tuning"
    tuning.mkdir(parents=True, exist_ok=True)
    task_file = tuning / "tasks.json"
    _write_evaluation_payload(task_file, dict(reference, sample_seed=20261203, tasks=[
        dict(environment=env, path_id=path_id) for env, path_id in selected
    ]))
    scores = []
    for eta in ETAS:
        records = []
        for mode in MODES:
            metrics = evaluate(task_file, tuning / f"{mode}_{eta:g}.json", DDIM, mode, "cuda", eta=eta)
            records.extend(metrics["records"])
        peaks = [row["peak_curvature"] for row in records if row.get("peak_curvature") is not None]
        attempted = sum(row.get("failure_reason") != "occupied_endpoint" for row in records)
        scores.append(dict(eta=eta, queries=len(records), attempted=attempted,
                           found=sum(row["found"] for row in records),
                           mean_peak=mean(peaks) if peaks else None,
                           **{key: sum(row[key] for row in records) for key in PASS_FIELDS}))
    stable = [row for row in scores if row["eta"] > 0 and row["found"] == row["attempted"] > 0]
    if not stable:
        raise RuntimeError("No positive DDIM guidance step produced finite paths on all tuning queries")
    best = max(stable, key=lambda row: (
        row["strict_1p6_ok"], row["curv_1p6_ok"], row["forb_ok"], -row["mean_peak"], -row["eta"],
    ))
    decision = dict(selected_eta=best["eta"], scores=scores, task_manifest=str(task_file))
    _write_evaluation_payload(DEST / "guidance_selection.json", decision)
    return best["eta"]


def benchmark():
    eta = tune_ddim()
    for device in DEVICES:
        for mode in MODES:
            for index, (method, _, count, checkpoint) in enumerate(ARMS):
                path = DEST / "records" / f"{device}_{mode}_{index:02d}_{method}.json"
                evaluate(TASKS, path, method, mode, device, count=count, checkpoint=checkpoint,
                         eta=eta if method == DDIM else None)


def markdown_row(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def history(path, key):
    if not path.exists():
        return []
    rows = {entry[key]: entry for entry in map(json.loads, path.read_text().splitlines())}
    return [rows[index] for index in sorted(rows)]


def write_report():
    heading = """# Task 17B · 同底座神经基线开发集验证

使用 [Task 17A 固定题单](../baselines_batch2a_20261203/tasks.json) 的 20 道 `val` 题。
静态和动态各评估一次，`mask_seed=20260821`，`p_mask=1`。
三个基线共用主线的地形 CNN、走廊分支、6 层 DiT 和 26 控制点边界锁定三次 B-Spline。
模型状态为 44 维白化自由控制点。训练数据为森林开发集的 10,000 条示范和 1,000 个验证请求。

## 训练收敛

Stage 1 使用相同的示范准入、UAV 掩码混合（0.5）、`safe_off_route` 和 AdamW（学习率 0.0001，batch 8）。
三个模型从随机权重开始训练。复用了主线对相同训练示范的目标样条拟合缓存，三组均按当前掩码重新做准入。
确定性模型使用白化坐标 MSE、走廊损失 0.1 和端点预测曲率辅助 0.05。
CFM 使用均匀时间、线性 OT 条件路径和速度 MSE，DDPM 使用 1,000 步 cosine 表与噪声 MSE。两者的走廊损失权重均为 0.1。
Stage 1 默认导出第 20 轮。验证避障通过率以固定的 1,000 个端点请求为分母，CFM 和 DDPM 使用 20 步采样，DDPM 在训练期的验证中关闭引导。

| 模型 | 已完成 epoch | 更新数 | 接纳 / 尝试（末轮） | 初轮 / 末轮训练 loss | 有观测通路且路径可通行（最近验证） | 训练墙钟 |
| --- | --- | --- | --- | --- | --- | --- |
"""
    lines = heading.rstrip().splitlines()
    for family in STAGE1_WEIGHTS:
        rows = history(WORK / family / "history.jsonl", "epoch")
        if not rows:
            lines.append(markdown_row(family, "待完成", "—", "—", "—", "—", "—"))
            continue
        first, last = rows[0], rows[-1]
        val = next(entry["validation"] for entry in reversed(rows) if entry["validation"])
        lines.append(markdown_row(
            family, last["epoch"], last["updates"], f'{last["admitted"]}/{last["attempted"]}',
            f'{first["training"]["loss"]:.5f} / {last["training"]["loss"]:.5f}',
            f'{val["contexts"] - val["failures"]}/{val["contexts"]}', f'{last["wall_seconds"] / 60:.1f} min',
        ))

    lines += ["", "确定性 Stage 2 使用单轨迹、特权稳定场、"
              "单位归一化 MGDA 和 SGD（学习率 0.001，batch 4，梯度裁剪 1.0）。"
              "初始状态及每 500 步在固定 100 题上验证，按主线的 5% 配对回归上限筛选最佳快照。"
              "20 题对比预先固定为 u10000，最佳准入快照另存。", ""]
    s2 = WORK / "det_spline_reg_stage2"
    rows = history(s2 / "validation.jsonl", "update")
    if rows:
        best = max((row for row in rows if row["admissible"]), key=lambda row: validation_key(row["validation"]))
        lines += ["| 快照 | Update | Val cost | Safe@1 | 通过配对回归筛选 |", "| --- | --- | --- | --- | --- |"]
        for label, entry in [("初始", rows[0]), ("最佳准入", best), ("最近", rows[-1])]:
            scores = entry["validation"]
            lines.append(markdown_row(label, entry["update"], fmt(scores["task_cost"]),
                                      f'{scores["safe_at_1"]:.0%}', "是" if entry["admissible"] else "否"))
        last = rows[-1]
        scores = last["validation"]
        lines += ["", f'第 {last["update"]:,} 步时，初始 Safe@1 合格题中有 '
                  f'{scores["strict_to_invalid_count"]}/{scores["strict_to_invalid_denominator"]} '
                  f'退步，新增 {scores["invalid_to_strict_count"]} 道合格题。'
                  f' [逐 500 步验证]({Path("../../../") / s2 / "validation.jsonl"})']
    else:
        lines.append("Stage 2 验证待完成。")

    lines += ["", "## DDIM 可见梯度引导", "",
              "DDIM 从 951 到 1 做 20 步确定性更新。每步对预测的干净白化状态反传。代价来自"
              "车辆中心可见可通行栅格的有符号距离、可见法向估算的纵向和横向支撑风险及解析曲率超限（1.6 m⁻¹）。"
              "梯度范数超过 1 时按单位范数缩放。统计的是每条轨迹在白化坐标中的引导步长。", ""]
    decision = DEST / "guidance_selection.json"
    if decision.exists():
        selection = read_json(decision)
        lines += [f"在与 20 题环境互斥的 6 道验证题上，跨双观测各测一次，最终选择 η={selection['selected_eta']:g}。"
                  "保留所有有效端点请求均返回有限路径的正步长，依次按 Strict 1.6、Curv 1.6、Forb、平均峰值曲率和较小步长选择。"
                  "η=0 作为同源参考。 [步长扫描与题单](guidance_selection.json)",
                  "", "| η | Found | Forb | Curv 1.6 | Strict 1.6 | Peak κ |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for score in selection["scores"]:
            counts = [f'{score[key]}/{score["queries"]}' for key in ("found", "forb_ok", "curv_1p6_ok", "strict_1p6_ok")]
            lines.append(markdown_row(f'{score["eta"]:g}', *counts, fmt(score["mean_peak"])))
    else:
        lines.append("等待 DDPM 权重达到第 20 轮后进行步长扫描。")

    lines += ["", "## 20 题对比及延迟", "",
              "所有通过数以 20 题为分母。放行精度为 Strict 通过数除以 Found 数。"
              "Len 与 Peak κ 以返回路径为分母。曲率审计使用与 Batch 2A 相同的 1,001 个解析样本。"
              "Gate@16 复用同一个 598 点 Visible Gate，所有拒绝计入全分母。"
              "CFM 与 DDIM 的地形 CNN 与走廊编码在一个查询中只算一次，"
              "带时间的引导 token 每步计算一次并广播给所有候选。", "",
              "新基线在旋转时只插值可见法向。K=1 和 Gate@16 的首个源在 CPU/GPU 间固定配对。"
              "Path MeanFlow 参考沿用 Batch 2A 的适配器，包括它的 K=1 栅格插值和设备端随机数规则。"
              "方法间的结果以同题同观测模式为配对单位。", "",
              "CPU 为 i7-1165G7，Torch 使用 1 个计算线程。GPU 为 RTX 2060，计时计入设备同步。"
              "Setup 包括规划输入准备及 DDIM 可见距离场。Query 包括模型前向、"
              "多步积分或去噪、DDIM 可见梯度、解码和筛选。通用观测生成、一次性权重加载和完整地形评分在两列之外。", ""]
    for device in DEVICES:
        for mode in MODES:
            found_rows = []
            for index, (method, label, _, _) in enumerate(ARMS):
                path = DEST / "records" / f"{device}_{mode}_{index:02d}_{method}.json"
                if not path.exists():
                    continue
                result = read_json(path)
                if not result["complete"]:
                    continue
                records, stats = result["records"], result["summary"]
                counts = [f'{stats["found_count"]}/20', *(f'{sum(row[key] for row in records)}/20' for key in PASS_FIELDS)]
                precision = "—"
                if stats["found_count"]:
                    strict_counts = [sum(row[key] for row in records) for key in ("strict_1p6_ok", "strict_2p1_ok")]
                    precision = " / ".join(f"{count / stats['found_count']:.0%}" for count in strict_counts)
                scalars = [fmt(stats[f"mean_{key}"]) for key in
                           ("path_length_m", "peak_curvature", "query_time_ms", "setup_time_ms")]
                found_rows.append(markdown_row(f"[{label}](records/{path.name})", *counts, precision, *scalars))
            if found_rows:
                columns = ("方法", "Found", "Clear", "Forb", "Stab", "Stab > .15", "Yaw", "Curv 1.6", "Curv 2.1",
                           "Strict 1.6", "Strict 2.1", "放行精度 1.6/2.1", "Len m", "Peak κ", "Query ms", "Setup ms")
                lines += [f"### `{mode}` · {device.upper()}", "", markdown_row(*columns),
                          markdown_row(*(["---"] * len(columns))), *found_rows, ""]
    if not any((DEST / "records").glob("*.json")):
        lines += ["等待训练完成及实测。", ""]
    lines += ["## 验收", ""]
    if (WORK / "pytest.log").is_file():
        results = (WORK / "pytest.log").read_text().splitlines()
        if results:
            lines.append(f"- pytest 共得到 `{results[-1]}`。按独立集零读取要求排除读取该数据的完整性测试。")
    if (WORK / "studio_health.json").is_file():
        health = read_json(WORK / "studio_health.json")
        lines.append(f"- Studio 重启后，`8788/api/health` 返回 `{health['status']}`。")
    lines.append("- 结果范围为开发集小样本验证。")
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.report_only:
        if not torch.cuda.is_available():
            raise RuntimeError("The comparison requires CPU and CUDA timing")
        benchmark()
    write_report()


if __name__ == "__main__":
    main()
