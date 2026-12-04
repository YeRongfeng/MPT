"""Build the Task 18E tables from paired development-set records."""

from pathlib import Path
from statistics import mean

import numpy as np

from baselines.validate_neural_baselines import ARMS, DDIM, DEST as NEURAL_VALIDATION, PASS_FIELDS, TASKS
from baselines.neural_baselines import CHECKPOINT_DIR, METHODS as NEURAL_METHODS
from simulation.benchmarks.val_stage2_ablation.comparison.evaluate import (
    ETA, HERE, MODES, VALIDATION, PMF_CPU, WORK, hybrid, write_json,
)

ASTAR = "Neural A* + Spline Fit"
BASE = hybrid.BASE_REFERENCE
CURV = hybrid.CURV_REFERENCE
NEW = "Hybrid step_15000"
STRICT = "strict_1p6_ok"
ABA = hybrid.ablation
CLASSIC_VALIDATION = TASKS.parent
CLASSICAL = (
    ("uneven_planner", "Uneven Planner"),
    ("t_hybrid_astar", "T-Hybrid Raw"),
    ("t_hybrid_astar_smooth", "T-Hybrid Smooth"),
    ("neural_astar", "Neural A* Raw"),
    ("neural_astar_spline", ASTAR),
)
LABELS = (
    "Det. Spline S1", "Det. Spline S2 step_10000", "CFM-ODE NFE=1 K=1", "CFM-ODE NFE=1 Gate@16",
    "CFM-ODE NFE=20 K=1", "CFM-ODE NFE=20 Gate@16",
    "Spline-DDIM + Guidance K=1", "Spline-DDIM + Guidance Gate@16",
)
MODE_LABELS = {"static_partial": "Static partial", "dynamic_partial": "Dynamic partial"}
CACHE_ROOTS = {
    **{name: ABA.ROOT for name in ABA.CHECKPOINTS},
    **{name: hybrid.RUN for name in hybrid.HYBRID},
    **{name: ABA.previous.RUN for name in (BASE, ABA.label(ABA.FULL, 10000), ABA.label(ABA.FULL, 12500))},
}
RATE_COLUMNS = (
    ("Found", "found"), ("Clear", "clear_ok"), ("Forb", "forb_ok"), ("Stab", "stab_ok"),
    ("Curv 1.6", "curv_1p6_ok"), ("Strict 1.6", STRICT), ("Strict 2.1", "strict_2p1_ok"),
)


def cache_path(tag, mode, name):
    return CACHE_ROOTS[name] / f"{tag}_{mode}.json"


def load_pmf(keys, tag):
    records = hybrid.cached_results(keys, tag)
    for mode in MODES:
        dest = cache_path(tag, mode, NEW)
        payload = VALIDATION.read(dest)
        if (payload["split"], payload["mask_seed"], payload["mode"]) != ("val", VALIDATION.SEED, mode):
            raise ValueError(f"Wrong protocol in {dest}")
        for arm in payload["arms"]:
            name, count = arm["name"], arm["count"]
            if Path(arm["checkpoint"]) != hybrid.HYBRID[name] or (mode, name, count) in records:
                raise ValueError(f"Wrong checkpoint or duplicate arm in {dest}")
            records[mode, name, count] = arm["records"]
    ABA.verify_pairing(records, keys)
    return {key: value for key, value in records.items() if key[1] in CACHE_ROOTS}


def check_records(records, reference, method, analytic=True):
    expected = {VALIDATION.key(row): row for row in reference}
    if len(records) != len(expected) or {VALIDATION.key(row) for row in records} != set(expected):
        raise ValueError(f"Wrong or incomplete task set for {method}")
    for row in records:
        paired = expected[VALIDATION.key(row)]
        if (row["method"] != method
                or any(row[k] != paired[k] for k in ("start", "goal", "mask_mode", "observation"))
                or (analytic and row["found"] and row["curvature_source"] != "analytic_1001")):
            raise ValueError(f"Unpaired input or audit for {method}, {VALIDATION.key(row)}")


def read_arm(path, reference, method, *, analytic=True, neural_options=None):
    result = VALIDATION.read(path)
    if (result.get("complete", True) is not True or result["split"] != "val"
            or result["mask_seed"] != VALIDATION.SEED):
        raise ValueError(f"Incomplete validation protocol in {path}")
    if neural_options is not None:
        checkpoint, device, count, nfe = neural_options
        stored_checkpoint = result.get("planner_checkpoint", result.get("checkpoint")) or checkpoint
        stored_count = result.get("num_candidates", result.get("count"))
        stored_eta = result.get("guidance_step")
        if (Path(stored_checkpoint).resolve() != checkpoint.resolve()
                or (result["device"], stored_count, result.get("nfe", nfe), stored_eta)
                != (device, count, nfe, ETA if method == DDIM else None)):
            raise ValueError(f"Wrong neural arm in {path}")
    records = result["records"]
    check_records(records, reference, method, analytic=analytic)
    return records, str(path)


def stats(source):
    records, path = source

    def describe(field):
        values = [row[field] for row in records if row.get(field) is not None]
        if not values:
            return dict(mean=None, p50=None, p95=None, n=0)
        return dict(mean=mean(values), p50=float(np.median(values)), p95=float(np.percentile(values, 95)),
                    n=len(values))

    counts = {name: sum(row[name] for row in records) for name in ("found", *PASS_FIELDS)}
    return dict(n=len(records), source=path, counts=counts,
                precision={field: counts[field] / counts["found"] if counts["found"] else None
                           for field in (STRICT, "strict_2p1_ok")},
                **{field: describe(field) for field in
                   ("path_length_m", "peak_curvature", "query_time_ms", "setup_time_ms")})


def result_row(name, count, checkpoint, quality_device, sources):
    return dict(name=name, candidates=count, checkpoint=str(checkpoint) if checkpoint else None,
                quality_device=quality_device, **{device: stats(arm) for device, arm in sources.items()})


def neural_rows(mode, tag, reference):
    rows = []
    for index, ((method, _, count, checkpoint), name) in enumerate(zip(ARMS[:8], LABELS, strict=True)):
        if tag == "full":
            paths = {"cuda": WORK / f"cuda_{index:02d}_{mode}.json"}
        else:
            paths = {device: NEURAL_VALIDATION / "records" / f"{device}_{mode}_{index:02d}_{method}.json"
                     for device in ("cuda", "cpu")}
        _, default_checkpoint, nfe = NEURAL_METHODS[method]
        checkpoint = checkpoint or CHECKPOINT_DIR / default_checkpoint
        sources = {device: read_arm(path, reference, method, neural_options=(checkpoint, device, count, nfe))
                   for device, path in paths.items()}
        rows.append(result_row(name, count, checkpoint, "cuda", sources))
    return rows


def pmf_rows(mode, tag, records, reference):
    rows = []
    for name in (BASE, CURV, NEW):
        for count, method in VALIDATION.METHODS.items():
            sources = {"cuda": (records[mode, name, count], str(cache_path(tag, mode, name)))}
            if tag == "screen":
                if name == BASE:
                    path = NEURAL_VALIDATION / "records" / f"cpu_{mode}_{8 + (count == 16):02d}_{method}.json"
                else:
                    index = 2 * tuple(PMF_CPU).index(name) + (count == 16)
                    path = WORK / f"cpu_{index:02d}_{mode}.json"
                sources["cpu"] = read_arm(path, reference, method)
            rows.append(result_row(f"Path MeanFlow {name} {VALIDATION.MODE_LABELS[count]}", count,
                                   (hybrid.CONTROLS | hybrid.HYBRID)[name], "cuda", sources))
    return rows


def classical_rows(mode, tag, reference, astar):
    if tag == "full":
        path = WORK / "astar.json"
        records = [row for row in astar["records"] if row["mask_mode"] == mode]
        expected = reference
        if len(records) == 200:
            by_terrain = [reference[i:i + 10] for i in range(0, len(reference), 10)]
            expected = [terrain[i] for terrain in by_terrain for i in (2, 7)]
        check_records(records, expected, "neural_astar_spline")
        return [result_row(ASTAR, 1, astar["checkpoint"], "cpu", {"cpu": (records, str(path))})]
    rows = []
    for method, name in CLASSICAL:
        path = CLASSIC_VALIDATION / "records" / f"{method}_{mode}.json"
        arm = read_arm(path, reference, method, analytic=not name.endswith("Raw"))
        rows.append(result_row(name, 1, VALIDATION.read(path).get("checkpoint"), "cpu", {"cpu": arm}))
    return rows


def terrain_delta(old, new):
    difference = np.array([int(after[STRICT]) - int(before[STRICT])
                           for before, after in zip(old, new, strict=True)])
    return 100 * difference.reshape(100, 10).mean(axis=1)


def paired_interval(differences, draws):
    low, high = np.percentile(differences[draws].mean(axis=1), [2.5, 97.5])
    return dict(delta_pp=float(differences.mean()), ci95_pp=[float(low), float(high)])


def ablation_summary(records):
    draws = np.random.default_rng(VALIDATION.SEED).integers(100, size=(10_000, 100))
    out = []
    for update in (10000, 12500, 15000):
        baseline = ABA.label(ABA.BASE, update)
        for family in (ABA.BASE, ABA.CF, ABA.CURV, ABA.FULL, "Hybrid"):
            name = ABA.label(family, update)
            if name not in CACHE_ROOTS:
                continue
            for count in VALIDATION.METHODS:
                modes = {mode: stats((records[mode, name, count], str(cache_path("full", mode, name))))
                         for mode in MODES}
                deltas = {mode: terrain_delta(records[mode, baseline, count], records[mode, name, count])
                          for mode in MODES}
                deltas["combined"] = np.mean(list(deltas.values()), axis=0)
                out.append(dict(name=name, update=update, candidates=count, baseline=baseline,
                                checkpoint=str((hybrid.CONTROLS | hybrid.HYBRID)[name]), modes=modes,
                                strict_total=sum(entry["counts"][STRICT] for entry in modes.values()),
                                paired_vs_baseline={mode: paired_interval(values, draws)
                                                    for mode, values in deltas.items()}))
    comparison = {
        sampling: paired_interval(np.mean([terrain_delta(records[mode, CURV, count], records[mode, NEW, count])
                                            for mode in MODES], axis=0), draws)
        for count, sampling in VALIDATION.MODE_LABELS.items()
    }
    return out, comparison


def pareto_data(by_size, ablation):
    result = {}
    for mode in MODES:
        full = by_size["full"][mode]
        screen = {row["name"]: row for row in by_size["screen"][mode]}
        points = []
        for row in [*full, *(row for row in screen.values()
                             if row["name"] in dict(CLASSICAL).values() and row["name"] != ASTAR)]:
            name, device = row["name"], row["quality_device"]
            quality = row[device]
            timing = row.get("query_reference", quality)
            points.append(dict(name=name, device=device, n=quality["n"],
                               strict_pct=100 * quality["counts"][STRICT] / quality["n"],
                               query_ms=timing["query_time_ms"]["mean"], latency_n=timing["n"]))
        shown = {point["name"] for point in points}
        for row in ablation:
            sampling = VALIDATION.MODE_LABELS[row["candidates"]]
            name = f'Path MeanFlow {row["name"]} {sampling}'
            if name in shown:
                continue
            quality = row["modes"][mode]
            points.append(dict(name=name, device="cuda", n=quality["n"], latency_n=quality["n"],
                               strict_pct=100 * quality["counts"][STRICT] / quality["n"],
                               query_ms=quality["query_time_ms"]["mean"],
                               ablation_family=row["name"].rsplit(" step_", 1)[0], sampling=sampling))
        comparable = [p for p in points if p["n"] == 1000]
        for p in points:
            p["pareto"] = p in comparable and not any(
                q["query_ms"] <= p["query_ms"] and q["strict_pct"] >= p["strict_pct"]
                and (q["query_ms"] < p["query_ms"] or q["strict_pct"] > p["strict_pct"])
                for q in comparable)
        result[mode] = points
    return result


def main():
    from simulation.benchmarks.val_stage2_ablation.comparison.figures import plot_pareto
    from simulation.benchmarks.val_stage2_ablation.comparison.report import write_report

    keys = ABA.task_keys()
    astar = VALIDATION.read(WORK / "astar.json")
    by_size = {}
    for tag, task_keys in keys.items():
        records = load_pmf(task_keys, tag)
        by_size[tag] = {}
        for mode in MODES:
            reference = records[mode, BASE, 1]
            classical = classical_rows(mode, tag, reference, astar)
            if tag == "full":
                classic_baselines = next(row["cpu"] for row in by_size["screen"][mode] if row["name"] == ASTAR)
                classical[0]["query_reference"] = {
                    key: classic_baselines[key] for key in ("source", "n", "query_time_ms")
                }
                classical[0]["cpu"]["timing_scope"] = "parallel quality evaluation"
            by_size[tag][mode] = [*classical,
                                  *neural_rows(mode, tag, reference),
                                  *pmf_rows(mode, tag, records, reference)]
        if tag == "full":
            ablation, comparison = ablation_summary(records)
    winner = next(row for row in ablation if (row["name"], row["candidates"]) == (NEW, 16))
    highlights = dict(hybrid_gate_total=winner["strict_total"],
                      hybrid_vs_baseline=winner["paired_vs_baseline"]["combined"], hybrid_vs_curv=comparison)
    for mode in MODES:
        prefix = mode.split("_")[0]
        highlights[f"hybrid_gate_{prefix}"] = winner["modes"][mode]["counts"][STRICT]
        row = next(row for row in by_size["screen"][mode] if row["checkpoint"] == winner["checkpoint"]
                   and row["candidates"] == 16)
        highlights[f"hybrid_screen_{prefix}"] = row["cuda"]["counts"][STRICT]
    if [highlights[key] for key in ("hybrid_gate_static", "hybrid_gate_dynamic",
                                    "hybrid_screen_static", "hybrid_screen_dynamic")] != [616, 398, 12, 10]:
        raise ValueError("Hybrid reproduction disagrees with Task 18D")
    data = dict(protocol=dict(dataset=str(VALIDATION.DATA), split="val", mask_seed=VALIDATION.SEED, p_mask=1.0,
                              tasks_per_mode={tag: len(values) for tag, values in keys.items()},
                              cuda="NVIDIA GeForce RTX 2060", cpu="Intel Core i7-1165G7",
                              analytic_audit_points=1001, visible_gate_points=598, ddim_eta=ETA),
                highlights=highlights, tables=by_size, ablation=ablation, pareto=pareto_data(by_size, ablation),
                astar={key: val for key, val in astar.items() if key != "records"},
                qualitative=VALIDATION.read(WORK / "qualitative_cases.json"))
    write_json(HERE / "summary.json", data, indent=2)
    write_report(data)
    plot_pareto(data["pareto"])


if __name__ == "__main__":
    main()
