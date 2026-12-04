"""Compare Task 18D milestones with the frozen Task 18C validation caches."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from path_meanflow.training.checkpoints import load_checkpoint
from path_meanflow.training.config import load_training_config
from simulation.benchmarks.val_stage2_ablation.factorial import evaluate_ablation as ablation


VALIDATION = ablation.VALIDATION
RUN = Path("runs/stage2_hybrid")
CONFIG = Path("configs/train/stage2_forest_hybrid.yaml")
UPDATES = (10000, 12500, 15000)
HYBRID = {ablation.label("Hybrid", update): RUN / f"step_{update}.pth" for update in UPDATES}
CONTROLS = ablation.CHECKPOINTS
CONTROL_NAMES = (*CONTROLS, ablation.previous.HISTORICAL_CONTROL)
BASE_REFERENCE = ablation.label(ablation.BASE, 10000)
CURV_REFERENCE = ablation.label(ablation.CURV, 12500)


def cached_results(keys, tag):
    results = ablation.read_18b(keys, tag)
    for mode in VALIDATION.MODES:
        path = ablation.ROOT / f"{tag}_{mode}.json"
        payload = VALIDATION.read(path)
        if (payload["split"], payload["mask_seed"], payload["mode"]) != ("val", VALIDATION.SEED, mode):
            raise ValueError(f"Wrong validation protocol in {path}")
        for arm in payload["arms"]:
            name = arm["name"]
            key = mode, name, arm["count"]
            if key in results or Path(arm["checkpoint"]) != CONTROLS[name]:
                raise ValueError(f"Duplicate arm or wrong checkpoint in {path}: {key}")
            results[key] = arm["records"]
    results.update(ablation.previous.historical_results(keys, tag))
    expected = {(mode, name, count) for mode in VALIDATION.MODES for name in CONTROL_NAMES for count in VALIDATION.METHODS}
    if set(results) != expected:
        raise ValueError(f"Incomplete validation caches for {tag}: {expected - set(results)}")
    ablation.verify_pairing(results, keys)
    return results


def training_tables():
    config = load_training_config(CONFIG, "stage2")
    indices = load_checkpoint(ablation.CHECKPOINTS[BASE_REFERENCE])["fixed_validation_indices"]
    history = VALIDATION.read(RUN / "history.json")
    steps, validation = history["steps"], history["validation"]
    if ([step["update"] for step in steps] != list(range(1, config.max_updates + 1))
            or any(step["attempted"] != 3 or step["admitted"] != 3 for step in steps)
            or [entry["update"] for entry in validation] != list(range(0, config.max_updates + 1, 500))):
        raise ValueError("Incomplete Hybrid training budget or fixed validation")
    best = load_checkpoint(RUN / "stage2_best.pth")["stage2_global_update"]
    rows = []
    for update, (name, path) in zip(UPDATES, HYBRID.items(), strict=True):
        checkpoint = load_checkpoint(path)
        if (checkpoint["stage2_global_update"] != update
                or not Path(checkpoint["source_checkpoint"]).samefile(ablation.PRIOR)
                or checkpoint["training_config"] != config.as_metadata()
                or checkpoint["fixed_validation_indices"] != indices
                or "optimizer_state_dict" in checkpoint):
            raise ValueError(f"Wrong Hybrid milestone: {path}")
        entry = validation[update // config.eval_every_updates]
        values = entry["validation"]
        if values != checkpoint["validation"]:
            raise ValueError(f"Wrong Hybrid validation record: {path}")
        hit_rate = sum(step["cf_placed_ratio"] for step in steps[:update]) / update
        regressions = [f'{values[f"{field}_count"]}/{values[f"{field}_denominator"]}'
                       for field in ablation.STAGE2_REGRESSIONS]
        trajectories = update * (config.batch_size + config.counterfactual_pairs_per_batch) * config.sources_per_context
        rows.append((name, entry["epoch"], f"{trajectories:,}", f"{hit_rate:.2%}", *regressions,
                     "通过" if entry["admissible"] else "未通过", f"step_{best}"))
    yield from ("## 训练预算与固定验证", "",
                *ablation.table(("模型", "Epoch", "累计训练轨迹", "目标障碍放置率", "Strict 回退", "Forb 回退",
                                 "Stab 回退", "Curv 回退", "准入", "训练内 best"), rows))


def ranking(full):
    rows = []
    for name in (*CONTROL_NAMES, *HYBRID):
        static, dynamic = (sum(record[VALIDATION.STRICT] for record in full[mode, name, 16]) for mode in VALIDATION.MODES)
        single = sum(record[VALIDATION.STRICT] for mode in VALIDATION.MODES for record in full[mode, name, 1])
        rows.append((name, static + dynamic, static, dynamic, single))

    def priority(row):
        name, total, _, dynamic, single = row
        return -total, -dynamic, -single, 3000 if name == ablation.previous.HISTORICAL_CONTROL else int(name.rsplit(" step_", 1)[1])

    return sorted(rows, key=priority)


def metric_tables(by_size):
    for tag, size in (("full", 1000), ("screen", 20)):
        results = by_size[tag]
        yield from (f"## {size:,} 题同题评测", "")
        for update in UPDATES:
            yield from (f"### u{update}", "")
            names = [ablation.label("Hybrid", update), *(ablation.label(arm, update) for arm in ablation.GROUPS[update])]
            for mode in VALIDATION.MODES:
                yield from (f"#### `{mode}`", "", VALIDATION.TABLE_HEADER)
                for count, sampling in VALIDATION.MODE_LABELS.items():
                    for name in names:
                        yield VALIDATION.table_row(f"{name} {sampling}", results[mode, name, count])
                yield ""
        if tag == "screen":
            yield from ("### 经典基线 / 2B 同题参考", "")
            for mode in VALIDATION.MODES:
                yield from (f"#### `{mode}`", "", VALIDATION.TABLE_HEADER,
                            *ablation.previous.baseline_rows(mode, {(mode, "frozen", 1): results[
                                mode, BASE_REFERENCE, 1
                            ]}), "")


def contrast_tables(full, full_keys):
    samples = ablation.previous.sample_terrains(full_keys, set())
    names = {*HYBRID, CURV_REFERENCE, *(ablation.label(ablation.BASE, update) for update in UPDATES)}
    statistics = {key: ablation.bootstrap_metrics(records, samples) for key, records in full.items() if key[1] in names}
    rates, conditional, combined = [], [], []
    fields = len(ablation.FIELDS)
    for update in UPDATES:
        name = ablation.label("Hybrid", update)
        controls = (ablation.label(ablation.BASE, update), CURV_REFERENCE)
        for count, sampling in VALIDATION.MODE_LABELS.items():
            for control in controls:
                differences = []
                for mode in VALIDATION.MODES:
                    hybrid, old = full[mode, name, count], full[mode, control, count]
                    point, draws = statistics[mode, name, count]
                    ref_point, ref_draws = statistics[mode, control, count]
                    delta, paired = point - ref_point, draws - ref_draws
                    differences.append((delta, paired))
                    values = ablation.intervals(delta, paired)
                    flips = Counter((a[VALIDATION.STRICT], b[VALIDATION.STRICT]) for a, b in zip(old, hybrid, strict=True))
                    prefix = (name, control, sampling, mode)
                    rates.append((*prefix, *values[:fields], f"{flips[False, True]} / {flips[True, False]}"))
                    conditional.append((*prefix, *values[fields:]))
                strict = ablation.FIELDS.index(VALIDATION.STRICT)
                point = np.mean([delta for delta, _ in differences], axis=0)
                draws = np.mean([paired for _, paired in differences], axis=0)
                combined.append((name, control, sampling, ablation.intervals(point, draws)[strict]))
    prefix_columns = ("模型", "对照", "采样", "观测")
    yield from ("## 地形配对 95% bootstrap 差值", "",
                *ablation.table((*prefix_columns, *ablation.RATE_COLUMNS, "Strict 1.6 改善 / 回退"), rates),
                "### 放行精度、曲率与延迟", "",
                *ablation.table((*prefix_columns, "精度 1.6 pp", "精度 2.1 pp", *ablation.TAIL_COLUMNS), conditional),
                "### 静动合计", "",
                *ablation.table((*prefix_columns[:3], "Strict 1.6 pp"), combined))


def main():
    torch.set_num_threads(1)
    training = list(training_tables())
    keys = ablation.task_keys()
    results = {tag: cached_results(tasks, tag) for tag, tasks in keys.items()}
    for tag, tasks in keys.items():
        results[tag].update(VALIDATION.evaluate(tasks, tuple(HYBRID), tag, run=RUN, checkpoints=HYBRID))
        ablation.verify_pairing(results[tag], tasks)
    full = results["full"]
    lines = ["## 1,000 题开发集快照排序", "",
             *ablation.table(("模型", "Gate@16 合计 / 2,000", "Gate@16 静态 / 1,000", "Gate@16 动态 / 1,000",
                              "K=1 合计 / 2,000"), ranking(full)),
             *training, *metric_tables(results), *contrast_tables(full, keys["full"])]
    (RUN / "TABLES.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
