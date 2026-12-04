"""Verify task pairing and build the CA20 tables and terrain-bootstrap intervals."""

from collections import Counter
import json

import numpy as np

from .evaluate import (
    ASTAR, ASTAR_CHECKPOINT, BUDGETS, CFM, DATA, DDIM, DET, HERE, NATIVE, NEURAL,
    OURS, PROTOCOL, STAGE2, STRICT, THYBRID, UNEVEN, UNEVEN_CONFIG, WORK,
    keys, paired_keys, queues,
)

METHODS = {
    OURS: "Path MeanFlow Hybrid 15000 updates (Ours), Gate@16",
    DDIM: "Spline-DDIM + Guidance (NFE=20, η=0.3, Gate@16)",
    CFM: "CFM-ODE (NFE=20, Gate@16)",
    DET: "Det. Spline + S2 (10000 updates, CNP-B)",
    ASTAR: "Neural A* + Spline Fit",
    UNEVEN: "Uneven Planner (1.6)",
    THYBRID: "T-Hybrid A* + Smooth",
}
STAGE_LABELS = {
    "baseline_main": "Baseline 10000 updates",
    "baseline_balanced": "Baseline 12500 updates",
    "baseline_strict_curvature": "Baseline 15000 updates",
    "counterfactual": "CF-Only 12500 updates",
    "curvature_margin": "CurvMargin-Only 12500 updates",
    "full": "Full (2-Pair) 15000 updates",
    OURS: "Hybrid (1P+2D) 15000 updates",
}
CONTROLS = {
    "counterfactual": "baseline_balanced",
    "curvature_margin": "baseline_balanced",
    "full": "baseline_strict_curvature",
    OURS: "baseline_strict_curvature",
}
MONTE_CARLO = 10_000
BOOTSTRAP_SEED = 20261204
COUNT_FIELDS = ("found", STRICT, "clear_ok", "forb_ok", "stab_ok", "curv_1p6_ok", "oracle_safe")
TIME_FIELDS = ("query_time_ms", "setup_time_ms")
CHECKPOINTS = STAGE2 | {name: entry[0] for name, entry in NEURAL.items()} | {ASTAR: ASTAR_CHECKPOINT}


def write_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def task_key(row):
    return row["environment"], row["path_id"]


def load_rows(filename, method, queue, device, tasks):
    filename = WORK / filename
    settings = {name: val for name, val in queues()[queue].items() if name != "tasks"}
    with filename.open() as log:
        config = json.loads(next(log))
        if config != dict(method=method, queue=queue, device=device, checkpoint=CHECKPOINTS.get(method),
                          settings=settings, tasks=[list(key) for key in tasks]):
            raise ValueError(f"{filename}: unexpected evaluation configuration")
        rows = [json.loads(line) for line in log]
    if list(map(task_key, rows)) != tasks:
        raise ValueError(f"{filename}: missing, repeated or reordered requests")
    return {task_key(row): row["values"] for row in rows}


def load_shards(method, tasks):
    rows = {}
    for index in range(4):
        rows.update(load_rows(f"{method}-{index}.jsonl", method, "Test-B", "cpu", tasks[index::4]))
    return {key: rows[key] for key in tasks}


def get_budget(rows, count):
    return {key: row[str(count)] for key, row in rows.items()}


def load_results():
    full_keys = keys("Test-B")
    paired = paired_keys()
    cpu_keys = paired[:20]
    stage2 = {
        name: load_rows(f"cuda-{name}.jsonl", name, "Test-B", "cuda", full_keys)
        for name in STAGE2
    }
    methods = {OURS: get_budget(stage2[OURS], 16)}
    methods.update({name: load_rows(f"cuda-{name}.jsonl", name, "Test-B", "cuda", full_keys)
                    for name in NEURAL})
    methods[ASTAR] = load_shards(ASTAR, full_keys)
    methods.update({name: load_shards(name, paired) for name in NATIVE})
    cpu = {
        name: load_rows(f"cpu-{name}.jsonl", name, "Test-B", "cpu", cpu_keys)
        for name in (OURS, *NEURAL, ASTAR)
    }
    review_pairs(methods, stage2, cpu)
    full_observation = load_rows("cuda-test-c.jsonl", OURS, "Test-C", "cuda", keys("Test-C"))
    for key, budgets in full_observation.items():
        for row in budgets.values():
            if task_key(row) != key or row["mask_mode"] != "full" or row["observation"]["extra_obstacle_count"]:
                raise ValueError(f"Unexpected Test-C observation for {key}")
            check_audit(row)
    return methods, stage2, cpu, full_observation


def check_audit(row):
    if row["found"] and row["curvature_source"] != "analytic_1001":
        if row.get("postprocess_status") != "safe_raw_fallback" or row[STRICT] or row["curv_1p6_ok"]:
            raise ValueError(f"Missing analytic strict audit for {row['method']} {task_key(row)}")
    if not row["found"] and any(row.get(field) for field in COUNT_FIELDS[1:-1]):
        raise ValueError(f"A no-path result passed an audit for {row['method']} {task_key(row)}")
    if row.get("oracle_safe") is False and row[STRICT]:
        raise ValueError(f"An oracle missed the released result for {row['method']} {task_key(row)}")


def review_pairs(methods, stage2, cpu):
    reference = methods[OURS]
    groups = list(methods.values())
    for name, rows in stage2.items():
        budgets = BUDGETS if name == OURS else (1, 16)
        groups.extend(get_budget(rows, count) for count in budgets)
    groups.extend(get_budget(cpu[OURS], count) for count in BUDGETS)
    groups.extend(rows for name, rows in cpu.items() if name != OURS)
    fields = ("start", "goal", "observation", "mask_mode")
    for rows in groups:
        for key, row in rows.items():
            if task_key(row) != key or any(row[name] != reference[key][name] for name in fields):
                raise ValueError(f"Unpaired request for {row['method']} {key}")
            check_audit(row)
    for key, rows in stage2[OURS].items():
        oracle_counts = [rows[str(k)]["oracle_passed_count"] for k in BUDGETS]
        if oracle_counts != sorted(oracle_counts):
            raise ValueError(f"Unexpected non-nested oracle on {key}")


def distribution(rows, field):
    values = [row[field] for row in rows.values() if row.get(field) is not None]
    result = {"n": len(values), "mean": None, "p50": None, "p95": None}
    if values:
        result.update(mean=float(np.mean(values)), p50=float(np.median(values)),
                      p95=float(np.percentile(values, 95)))
    return result


def stats(rows):
    counts = {field: sum(row[field] for row in rows.values())
              for field in COUNT_FIELDS if all(field in row for row in rows.values())}
    found = counts["found"]
    return dict(n=len(rows), counts=counts, precision=counts[STRICT] / found if found else None,
                failure_reasons=dict(Counter(row["failure_reason"] for row in rows.values() if not row["found"])),
                curvature_sources=dict(Counter(row["curvature_source"] for row in rows.values() if row["found"])),
                **{field: distribution(rows, field) for field in (*TIME_FIELDS, "process_wall_ms")})


def ratios(num, den):
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def resampled(rows, draws):
    # CA20 has exactly ten tasks per terrain (full) or one (paired/Test-C).
    ordered = [rows[key] for key in sorted(rows)]
    terrains = len({key[0] for key in rows})
    shape = (terrains, -1)
    columns = {}
    for field in COUNT_FIELDS:
        if field in ordered[0]:
            counts = np.array([row[field] for row in ordered]).reshape(shape).sum(1)
            columns[field] = counts[draws].sum(1) / len(rows)
    columns["precision"] = ratios(columns[STRICT], columns["found"])
    for field in TIME_FIELDS:
        values = np.array([row.get(field, np.nan) for row in ordered], dtype=float).reshape(shape)
        totals = np.nansum(values, axis=1)
        denominators = np.isfinite(values).sum(1)
        columns[field] = ratios(totals[draws].sum(1), denominators[draws].sum(1))
    return columns


def intervals(columns):
    return {
        field: np.quantile(vals[np.isfinite(vals)], [.025, .975]).tolist() if np.isfinite(vals).any() else None
        for field, vals in columns.items()
    }


def difference(left, right):
    return intervals({field: values - right[field] for field, values in left.items() if field in right})


def build_summary(methods, stage2, cpu, full_observation):
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 100, size=(MONTE_CARLO, 100))
    paired = {method: {key: rows[key] for key in paired_keys()} for method, rows in methods.items()}
    ablation = {
        method: {str(k): get_budget(rows, k) for k in (1, 16)}
        for method, rows in stage2.items()
    }
    full = {method: rows for method, rows in methods.items() if method not in NATIVE}
    cpu_twenty = cpu | {OURS: get_budget(cpu[OURS], 16)}
    full_draws = {method: resampled(rows, draws) for method, rows in full.items()}
    paired_draws = {method: resampled(rows, draws) for method, rows in paired.items()}
    summary = dict(
        protocol=dict(dataset=str(DATA), frozen_protocol=str(PROTOCOL),
                      observation_implementation="apps.studio.engine.observation_for",
                      queues={key: queues()[key] for key in ("Test-B", "Test-C")},
                      paired_tasks=paired_keys(), cpu_timing_tasks=paired_keys()[:20],
                      curvature=dict(limit_m_inv=1.6, analytic_samples=1001),
                      visible_gate_samples=598, stability="stability_map.npz",
                      uneven=dict(config=str(UNEVEN_CONFIG), max_kap=1.6, max_steer=0.394179, timeout_s=180)),
        hardware=dict(cpu="Intel Core i7-1165G7", gpu="NVIDIA GeForce RTX 2060", cpu_threads=1),
        bootstrap=dict(replicates=MONTE_CARLO, seed=BOOTSTRAP_SEED, unit="terrain", terrains=100,
                       interval="95% percentile", pairing="same sampled terrain IDs for every arm"),
        checkpoints=CHECKPOINTS, method_names=METHODS, stage2_names=STAGE_LABELS,
        table_iii_a={method: stats(rows) for method, rows in paired.items()},
        table_iii_b={method: stats(rows) for method, rows in full.items()},
        cpu_timing_20={method: stats(rows) for method, rows in cpu_twenty.items()},
        stage2={method: {k: stats(rows) for k, rows in values.items()}
                for method, values in ablation.items()},
        stage2_controls=CONTROLS,
        proposal_budget={str(k): dict(cuda=stats(get_budget(stage2[OURS], k)),
                                      cpu=stats(get_budget(cpu[OURS], k))) for k in BUDGETS},
        test_c={str(k): stats(get_budget(full_observation, k)) for k in (1, 16)},
    )
    for key, samples in (("table_iii_a", paired_draws), ("table_iii_b", full_draws)):
        for method, draws_for_method in samples.items():
            row = summary[key][method]
            row["ci95"] = intervals(draws_for_method)
            if method != OURS:
                row["ours_minus_method_ci95"] = difference(samples[OURS], draws_for_method)
        astar = summary[key][ASTAR]
        astar["parallel_quality_run_timing"] = {field: astar[field] for field in TIME_FIELDS}
        for field in TIME_FIELDS:
            astar["ci95"].pop(field)
            astar["ours_minus_method_ci95"].pop(field)
            astar[field] = summary["cpu_timing_20"][ASTAR][field]
        astar["timing_subset"] = "first 20 paired terrains, single CPU thread"
    summary["test_b_paired_hybrid"] = {
        str(k): stats({key: ablation[OURS][str(k)][key] for key in paired_keys()}) for k in (1, 16)
    }
    for method, values in ablation.items():
        for k, rows in values.items():
            target = summary["stage2"][method][k]
            draw_rates = resampled(rows, draws)
            target["ci95"] = intervals(draw_rates)
            if method in CONTROLS:
                control = ablation[CONTROLS[method]][k]
                target["minus_matched_baseline_ci95"] = difference(draw_rates, resampled(control, draws))
    return summary


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def measurement(item):
    return "—" if item["mean"] is None else f"{item['mean']:,.2f}"


def rate(row, metric):
    return f"{row['counts'][metric]}/{row['n']:,}"


def interval_text(interval, signed=False):
    if interval is None:
        return "—"
    sign = "+" if signed else ""
    return f"[{100 * interval[0]:{sign}.2f}, {100 * interval[1]:{sign}.2f}]"


def report_table(data, *, full):
    heading = ("| 方法 | Strict 1.6" + (" [95% CI]" if full else "") +
               " | Forb | Stab | Curv 1.6 | Prec. | 平均 Query (+Setup), ms |\n"
               "| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    lines = [heading]
    for method, name in METHODS.items():
        if full and method in NATIVE:
            lines.append(f"| {name} | — | — | — | — | — | 见 III-A |")
            continue
        row = data["table_iii_b" if full else "table_iii_a"][method]
        timing = data["cpu_timing_20"][method] if method == ASTAR else row
        device = "RTX 2060" if method in (OURS, *NEURAL) else "CPU"
        query = measurement(timing["query_time_ms"])
        setup = measurement(timing["setup_time_ms"])
        timing_label = f"{device} {query} (+{setup})"
        missing = [f"{field} n={row[column]['n']}" for field, column in
                   (("Query", "query_time_ms"), ("Setup", "setup_time_ms"))
                   if row[column]["n"] < row["n"]]
        if missing and method in NATIVE:
            timing_label += f" · {', '.join(missing)}"
        if method == ASTAR:
            timing_label += " · 20 题"
        quality = [rate(row, metric) for metric in (STRICT, "forb_ok", "stab_ok", "curv_1p6_ok")]
        if full:
            quality[0] += " " + interval_text(row["ci95"][STRICT]) + "%"
        lines.append(f"| {name} | {' | '.join(quality)} | {percent(row['precision'])} | {timing_label} |")
    return "\n".join(lines)


def report_stage2(data):
    lines = [
        "| 权重 | 推理 | Found | Forb | Stab | Curv 1.6 | Strict 1.6 | Prec. | ΔStrict [95% CI], pp |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, name in STAGE_LABELS.items():
        for k, budget in (("1", "K=1"), ("16", "Gate@16")):
            row = data["stage2"][method][k]
            counts = [rate(row, field) for field in ("found", "forb_ok", "stab_ok", "curv_1p6_ok", STRICT)]
            delta = "—"
            if method in CONTROLS:
                control = data["stage2"][CONTROLS[method]][k]
                point = 100 * (row["counts"][STRICT] - control["counts"][STRICT]) / row["n"]
                delta = f"{point:+.2f} " + interval_text(row["minus_matched_baseline_ci95"][STRICT], signed=True)
            lines.append(f"| {name} | {budget} | {' | '.join(counts)} | {percent(row['precision'])} | {delta} |")
    return "\n".join(lines)


def report_budgets(data):
    lines = [
        "| K | Found | Strict 1.6 | Prec. | Oracle Safe@K | RTX 2060 ms | CPU ms |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, stats_by_device in data["proposal_budget"].items():
        gpu, cpu = stats_by_device["cuda"], stats_by_device["cpu"]
        lines.append(f"| {k} | {rate(gpu, 'found')} | {rate(gpu, STRICT)} | {percent(gpu['precision'])} | "
                     f"{rate(gpu, 'oracle_safe')} | {measurement(gpu['query_time_ms'])} | "
                     f"{measurement(cpu['query_time_ms'])} |")
    return "\n".join(lines)


def report_test_c(data):
    lines = [
        "| 观测 | 推理 | Found | Strict 1.6 | Prec. | Oracle | RTX 2060 Query ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (("Test-B 同题子集", "test_b_paired_hybrid"), ("Test-C", "test_c")):
        for k, row in data[key].items():
            name = "K=1" if k == "1" else "Gate@16"
            lines.append(f"| {label} | {name} | {rate(row, 'found')} | {rate(row, STRICT)} | "
                         f"{percent(row['precision'])} | {rate(row, 'oracle_safe')} | "
                         f"{measurement(row['query_time_ms'])} |")
    return "\n".join(lines)


def report_cpu(data):
    lines = [
        "| 方法 | 平均 Query ms | p50 ms | p95 ms | 平均 Setup ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method, row in data["cpu_timing_20"].items():
        timing = row["query_time_ms"]
        lines.append(f"| {METHODS[method]} | {measurement(timing)} | {timing['p50']:,.2f} | "
                     f"{timing['p95']:,.2f} | {measurement(row['setup_time_ms'])} |")
    return "\n".join(lines)
