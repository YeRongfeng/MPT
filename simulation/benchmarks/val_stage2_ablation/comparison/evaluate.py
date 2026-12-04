"""Evaluate Task 18E on the existing 经典基线 and Task 18C development requests."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import torch

from baselines.validate_neural_baselines import ARMS, DDIM, MODES
from baselines.evaluate import score_plan
from baselines.neural_astar import FOREST_CHECKPOINT, plan_neural_astar_spline
from baselines.neural_baselines import plan_neural_baseline
from baselines.path_meanflow import plan_path_meanflow
from simulation.benchmarks.val_stage2_ablation.hybrid import evaluate_hybrid as hybrid

HERE = Path(__file__).resolve().parent
WORK = Path("runs/val_stage2_comparison")
VALIDATION = hybrid.VALIDATION
PMF_CPU = {hybrid.CURV_REFERENCE: hybrid.CONTROLS[hybrid.CURV_REFERENCE],
           "Hybrid step_15000": hybrid.HYBRID["Hybrid step_15000"]}
ETA = 0.3
ASTAR_LIMIT_S = 20 * 60


def write_json(path, payload, *, indent=None):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=indent) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def constrain_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def evaluate_arms(keys, device):
    if device == "cuda":
        arms = [(name, method, count, checkpoint) for method, name, count, checkpoint in ARMS[:8]]
    else:
        arms = [(name, method, count, checkpoint) for name, checkpoint in PMF_CPU.items()
                for count, method in VALIDATION.METHODS.items()]
    for index, (name, method, count, checkpoint) in enumerate(arms):
        for mode in MODES:
            dest = WORK / f"{device}_{index:02d}_{mode}.json"
            protocol = dict(name=name, method=method, count=count, device=device, mode=mode,
                            checkpoint=str(checkpoint) if checkpoint else None,
                            guidance_step=ETA if method == DDIM else None,
                            split="val", mask_seed=VALIDATION.SEED)
            records = []
            if dest.is_file():
                saved = VALIDATION.read(dest)
                records = saved["records"]
                if (any(saved[k] != v for k, v in protocol.items())
                        or list(map(VALIDATION.key, records)) != keys[:len(records)]):
                    raise ValueError(f"Wrong protocol or task order in {dest}")
                if len(records) == len(keys):
                    continue
            started = perf_counter()
            for key in keys[len(records):]:
                task = VALIDATION.task_for(key, mode)
                inputs = task.planner_view()
                if device == "cuda":
                    plan = plan_neural_baseline(inputs, method=method, device=device, count=count,
                                                source_seed=VALIDATION.SEED, checkpoint=checkpoint,
                                                eta=protocol["guidance_step"])
                else:
                    plan = plan_path_meanflow(inputs, device=device, num_candidates=count,
                                              source_seed=VALIDATION.SEED, checkpoint=str(checkpoint))
                records.append(score_plan(method, task, plan, 0., mode))
                if len(records) % 100 == 0 or len(records) == len(keys):
                    write_json(dest, dict(protocol, records=records))
                    print(f"{device} {name} {mode} {len(records)}/{len(keys)} "
                          f"({perf_counter() - started:.1f}s this run)", flush=True)


def astar_terrain(job):
    keys, endpoints = job
    results = []
    for key in keys:
        env, path_id = key
        for mode in MODES:
            task = VALIDATION.make_task(VALIDATION.DATA / "val" / env, path_id, mask_mode=mode,
                                   mask_seed=VALIDATION.SEED, endpoint_poses=endpoints[key])
            plan = plan_neural_astar_spline(task.planner_view(), checkpoint=FOREST_CHECKPOINT, device="cpu")
            results.append(score_plan("neural_astar_spline", task, plan, 0., mode))
    return results


def evaluate_astar(keys, workers):
    dest = WORK / "astar.json"
    if dest.exists():
        return
    by_terrain = {env: [key for key in keys if key[0] == env] for env in sorted({env for env, _ in keys})}
    # Select the third and eighth requests of each terrain before measuring runtime.
    subset = {env: [tasks[2], tasks[7]] for env, tasks in by_terrain.items()}
    endpoints = VALIDATION.validation_endpoints()
    started = perf_counter()

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=constrain_threads) as pool:
        def run(groups, label):
            jobs = [(tasks, {key: endpoints[key] for key in tasks}) for tasks in groups.values()]
            records = []
            for index, rows in enumerate(pool.map(astar_terrain, jobs), 1):
                records.extend(rows)
                if index % 10 == 0:
                    print(f"Neural A* {label} {index}/{len(jobs)} terrains "
                          f"({perf_counter() - started:.1f}s total)", flush=True)
            return records

        records = run(subset, "200-task subset")
        subset_seconds = perf_counter() - started
        estimated_seconds = 5 * subset_seconds
        if estimated_seconds <= ASTAR_LIMIT_S:
            remaining = {env: [key for key in tasks if key not in subset[env]]
                         for env, tasks in by_terrain.items()}
            records.extend(run(remaining, "remaining tasks"))

    records.sort(key=lambda row: (row["mask_mode"], *VALIDATION.key(row)))
    counts = Counter(row["mask_mode"] for row in records)
    write_json(dest, dict(records=records, name="Neural A* + Spline Fit", count=1, device="cpu",
                          checkpoint=str(FOREST_CHECKPOINT.relative_to(Path.cwd())),
                          split="val", mask_seed=VALIDATION.SEED, workers=workers,
                          counts=counts, subset_seconds=subset_seconds,
                          full_estimated_seconds=estimated_seconds, wall_seconds=perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("cpu", "cuda", "astar"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    constrain_threads()
    WORK.mkdir(parents=True, exist_ok=True)
    keys = hybrid.ablation.task_keys()
    if args.run == "astar":
        evaluate_astar(keys["full"], args.workers)
    else:
        evaluate_arms(keys["full" if args.run == "cuda" else "screen"], args.run)


if __name__ == "__main__":
    main()
