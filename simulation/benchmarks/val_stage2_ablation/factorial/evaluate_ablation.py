"""Evaluate Task 18C with Task 18B's frozen development-set requests."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from path_meanflow.training.checkpoints import load_checkpoint
from simulation.benchmarks.val_stage2_ablation.full_budget import evaluate_full as previous


ROOT = Path("runs/val_stage2_ablation")
RELEASE = Path("data/releases")
PRIOR = RELEASE / "forest_stage1_prior.pth"
VALIDATION = previous.validation
BASE, CF, CURV, FULL = "Baseline", "CF-Only", "CurvMargin-Only", "Full"
GROUPS = {10000: (BASE, CF, CURV, FULL), 12500: (BASE, CF, CURV, FULL), 15000: (BASE, FULL)}
RELEASES = {10000: "main", 12500: "balanced", 15000: "strict_curv"}
ABLATIONS = {CF: Path("runs/stage2_counterfactual"), CURV: Path("runs/stage2_curvature_margin")}
FIELDS = previous.FIELDS
RATE_COLUMNS = ("Forb", "Stab", "Curv 1.6", "Curv 2.1", "Strict 1.6", "Strict 2.1")
TAIL_COLUMNS = ("Peak κ p50", "Peak κ p95", "Query 均值 ms", "Query p50 ms", "Query p95 ms")
STAGE2_REGRESSIONS = previous.REGRESSION_FIELDS


def label(arm, update):
    return f"{arm} step_{update}"


CHECKPOINTS = {}
for update, arms in GROUPS.items():
    CHECKPOINTS[label(BASE, update)] = RELEASE / f"forest_stage2_{RELEASES[update]}.pth"
    for arm in arms[1:]:
        run = previous.RUN if arm == FULL else ABLATIONS[arm]
        CHECKPOINTS[label(arm, update)] = run / f"step_{update}.pth"


def task_keys():
    manifest = VALIDATION.read(VALIDATION.TASKS)
    if (Path(manifest["dataset"]), manifest["split"], manifest["mask_seed"], manifest["p_mask"]) != (
        VALIDATION.DATA, "val", VALIDATION.SEED, 1.0,
    ):
        raise ValueError("Expected the frozen classic-baseline development manifest")
    screen = list(map(VALIDATION.key, manifest["tasks"]))
    full = sorted(VALIDATION.validation_endpoints())
    if (len(screen) != 20 or len(set(screen)) != 20 or not set(screen) <= set(full)
            or sorted(Counter(env for env, _ in full).values()) != [10] * 100):
        raise ValueError("Expected 20 frozen requests and 100 terrains of 10 validation requests")
    return {"screen": screen, "full": full}


def verify_checkpoints():
    validation_indices = None
    for name, path in CHECKPOINTS.items():
        checkpoint = load_checkpoint(path)
        arm, update = name.rsplit(" step_", 1)
        if (checkpoint["stage2_global_update"] != int(update)
                or not Path(checkpoint["source_checkpoint"]).samefile(PRIOR)):
            raise ValueError(f"Wrong training budget or Stage 1 origin in {path}")
        if validation_indices is None:
            validation_indices = checkpoint["fixed_validation_indices"]
        if checkpoint["fixed_validation_indices"] != validation_indices:
            raise ValueError(f"Wrong fixed validation indices in {path}")
        if arm in ABLATIONS:
            config = checkpoint["training_config"]
            expected_factors = (True, None, None, 2) if arm == CF else (False, 1.4, 600, 4)
            factors = tuple(config[field] for field in (
                "counterfactual_pairing", "curvature_safe_limit", "curvature_num_points", "batch_size",
            ))
            if (factors != expected_factors
                    or config.get("resume_checkpoint") is not None or "optimizer_state_dict" in checkpoint):
                raise ValueError(f"Wrong ablation recipe or milestone contents in {path}")


def read_18b(keys, tag):
    """Check the Task 18B records against the requested checkpoints and tasks."""
    results = {}
    for mode in VALIDATION.MODES:
        path = previous.RUN / f"{tag}_{mode}.json"
        payload = VALIDATION.read(path)
        if (payload["split"], payload["mask_seed"], payload["mode"]) != ("val", VALIDATION.SEED, mode):
            raise ValueError(f"Wrong protocol in {path}")
        for arm in payload["arms"]:
            name = arm["name"]
            if name == "frozen":
                name = label(BASE, 10000)
            elif name.startswith("step_"):
                name = f"{FULL} {name}"
            if name not in CHECKPOINTS:
                continue
            if (Path(arm["checkpoint"]) != CHECKPOINTS[name]
                    or [VALIDATION.key(record) for record in arm["records"]] != keys):
                raise ValueError(f"Wrong checkpoint or task list in {path} for {name}")
            results[mode, name, arm["count"]] = arm["records"]
    if any((mode, label(BASE, 10000), count) not in results
           for mode in VALIDATION.MODES for count in VALIDATION.METHODS):
        raise ValueError(f"Missing step_10000 baseline in Task 18B {tag} cache")
    return results


def verify_pairing(results, keys):
    endpoints = VALIDATION.validation_endpoints()
    for (mode, name, count), records in results.items():
        reference = results[mode, label(BASE, 10000), 1]
        for key, record, paired in zip(keys, records, reference, strict=True):
            if (VALIDATION.key(record) != key or record["mask_mode"] != mode
                    or record["observation"]["mask_seed"] != VALIDATION.SEED
                    or record["method"] != VALIDATION.METHODS[count]
                    or any(record[field] != paired[field] for field in ("start", "goal", "observation"))
                    or not np.array_equal([record["start"], record["goal"]], endpoints[key])
                    or (record["found"] and record["curvature_source"] != "analytic_1001")):
                raise ValueError(f"Unpaired input or curve audit for {name}, {mode}, K={count}, {key}")


def evaluate(keys, tag):
    results = read_18b(keys, tag)
    verify_pairing(results, keys)
    names = tuple(name for name in CHECKPOINTS if (VALIDATION.MODES[0], name, 1) not in results)
    available = {(mode, name, count) for mode in VALIDATION.MODES for count in VALIDATION.METHODS
                 for name in CHECKPOINTS if name not in names}
    if set(results) != available:
        raise ValueError(f"Incomplete Task 18B cache for {tag}")
    results.update(VALIDATION.evaluate(keys, names, tag, run=ROOT, checkpoints=CHECKPOINTS))
    verify_pairing(results, keys)
    return results


def bootstrap_metrics(records, samples):
    """Recompute each arm's conditional metrics within every shared terrain draw."""
    rates = np.array([[record[field] for field in FIELDS] for record in records])
    found = np.array([record["found"] for record in records])
    peaks = np.array([record["peak_curvature"] if record["found"] else np.nan for record in records])
    query = np.array([record["query_time_ms"] for record in records])

    def metrics(indices):
        totals = rates[indices].sum(axis=1)
        releases = found[indices].sum(axis=1, keepdims=True)
        precision = np.divide(100 * totals[:, -2:], releases, where=releases > 0,
                              out=np.full((len(indices), 2), np.nan))
        latency = query[indices]
        return np.column_stack((
            100 * totals / indices.shape[1], precision, np.nanpercentile(peaks[indices], (50, 95), axis=1).T,
            latency.mean(axis=1), np.percentile(latency, (50, 95), axis=1).T,
        ))

    point = metrics(np.arange(len(records))[None, :])[0]
    return point, np.concatenate([metrics(chunk) for chunk in np.array_split(samples, 40)])


def intervals(point, draws):
    lo, hi = np.nanpercentile(draws, (2.5, 97.5), axis=0)
    return [f"{d:+.2f} [{a:+.2f}, {b:+.2f}]" for d, a, b in zip(point, lo, hi, strict=True)]


def table(columns, rows):
    return [previous.row(*columns), previous.row(*("---" for _ in columns)),
            *(previous.row(*values) for values in rows), ""]


def metric_tables(by_size):
    for tag, size in (("full", 1000), ("screen", 20)):
        results = by_size[tag]
        yield from (f"## {size:,} 题同题评测", "")
        for update, arms in GROUPS.items():
            yield from (f"### u{update}", "")
            for mode in VALIDATION.MODES:
                yield from (f"#### `{mode}`", "", VALIDATION.TABLE_HEADER)
                for count, sampling in VALIDATION.MODE_LABELS.items():
                    for arm in arms:
                        name = label(arm, update)
                        yield VALIDATION.table_row(f"{arm} {sampling}", results[mode, name, count])
                yield ""
        if tag == "screen":
            yield from ("### 经典基线 / 2B 参考", "")
            for mode in VALIDATION.MODES:
                yield from (f"#### `{mode}`", "", VALIDATION.TABLE_HEADER,
                            *previous.baseline_rows(mode, {(mode, "frozen", 1): results[
                                mode, label(BASE, 10000), 1
                            ]}), "")


def candidate_ranking(full):
    ranked = []
    for update, arms in GROUPS.items():
        for arm in arms:
            name = label(arm, update)
            static, dynamic = [
                sum(record[VALIDATION.STRICT] for record in full[mode, name, 16]) for mode in VALIDATION.MODES
            ]
            single = sum(record[VALIDATION.STRICT] for mode in VALIDATION.MODES for record in full[mode, name, 1])
            ranked.append((name, static + dynamic, dynamic, single, update))
    ranked.sort(key=lambda row: (-row[1], -row[2], -row[3], row[4]))
    yield from ("## 1,000 题开发集快照排序", "",
                *table(("模型", "Gate@16 静动合计 / 2,000", "Gate@16 动态 / 1,000",
                        "K=1 静动合计 / 2,000"), (row[:4] for row in ranked)))


def contrast_tables(full, full_keys):
    samples = previous.sample_terrains(full_keys, set())
    rate_rows, other_rows, effect_rows, tail_rows = [], [], [], []
    main_columns = ("更新", "观测", "采样", "模型")
    for mode in VALIDATION.MODES:
        for count, sampling in VALIDATION.MODE_LABELS.items():
            for update, arms in GROUPS.items():
                prefix = (f"step_{update}", mode, sampling)
                records = {arm: full[mode, label(arm, update), count] for arm in arms}
                stats = {arm: bootstrap_metrics(values, samples) for arm, values in records.items()}
                for arm, (point, draws) in stats.items():
                    tail_rows.append((*prefix, arm, *(f"{v:.2f}" for v in point[len(FIELDS):])))
                    if arm == BASE:
                        continue
                    base_point, base_draws = stats[BASE]
                    values = intervals(point - base_point, draws - base_draws)
                    flips = Counter((a[VALIDATION.STRICT], b[VALIDATION.STRICT])
                                    for a, b in zip(records[BASE], records[arm], strict=True))
                    rate_rows.append((*prefix, arm, *values[:len(FIELDS)],
                                      f"{flips[False, True]} / {flips[True, False]}"))
                    other_rows.append((*prefix, arm, *values[len(FIELDS):]))
                if update == 15000:
                    continue
                b, cf, curv, both = [np.vstack(stats[arm])[:, :len(FIELDS)] for arm in arms]
                for effect, delta in (
                    ("有曲率裕度时加 CF", both - curv),
                    ("有 CF 时加曲率裕度", both - cf),
                    ("交互", both - cf - curv + b),
                ):
                    effect_rows.append((*prefix, effect, *intervals(delta[0], delta[1:])))
    yield from ("## 1,000 题地形配对差值", "",
                *table((*main_columns, *RATE_COLUMNS, "Strict 1.6 改善 / 回退"), rate_rows),
                "### 放行精度、曲率与延迟差值", "",
                *table((*main_columns, "精度 1.6 pp", "精度 2.1 pp", *TAIL_COLUMNS), other_rows),
                "### 条件效应与交互", "",
                *table((*main_columns[:-1], "效应", *RATE_COLUMNS), effect_rows),
                "### 放行精度、曲率与延迟原值", "",
                *table((*main_columns, "精度 1.6 %", "精度 2.1 %", *TAIL_COLUMNS), tail_rows))


def training_tables():
    budgets, validation = [], []
    for arm, run in (*ABLATIONS.items(), (FULL, previous.RUN)):
        history = VALIDATION.read(run / "history.json")
        steps = history["steps"]
        final = 15000 if arm == FULL else 12500
        if ([entry["update"] for entry in steps] != list(range(1, final + 1))
                or [entry["update"] for entry in history["validation"]] != list(range(0, final + 1, 500))):
            raise ValueError(f"Incomplete training history under {run}")
        best = load_checkpoint(run / "stage2_best.pth")["stage2_global_update"]
        trajectories_per_context = 4 if arm == CURV else 8
        for entry in history["validation"]:
            update = entry["update"]
            if update not in GROUPS:
                continue
            counts = Counter(record["admitted"] * trajectories_per_context for record in steps[:update])
            budgets.append((arm, update, sum(k * v for k, v in counts.items()), counts[16],
                            update - counts[16], best))
            values = entry["validation"]
            regressions = [f'{values[f"{field}_count"]}/{values[f"{field}_denominator"]}'
                           for field in STAGE2_REGRESSIONS]
            validation.append((arm, update, *regressions, "通过" if entry["admissible"] else "未通过"))
    yield from ("## 训练预算与固定验证", "",
                *table(("模型", "更新数", "训练轨迹总数", "16 条的步数", "不足 16 条的步数", "best 更新数"), budgets),
                *table(("模型", "更新数", "Strict 回退", "Forb 回退", "Stab 回退", "Curv 回退", "准入"), validation))


def main():
    torch.set_num_threads(1)
    verify_checkpoints()
    keys = task_keys()
    ROOT.mkdir(parents=True, exist_ok=True)
    results = {tag: evaluate(tasks, tag) for tag, tasks in keys.items()}
    full = results["full"]
    lines = [*candidate_ranking(full), *metric_tables(results), *contrast_tables(full, keys["full"]),
             *training_tables()]
    (ROOT / "TABLES.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
