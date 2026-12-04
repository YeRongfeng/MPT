"""Replay the four frozen classic-baseline development requests and audit the returned paths."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from baselines.evaluate import _plan_one, score_plan
from baselines.neural_astar import FOREST_CHECKPOINT
from baselines.neural_baselines import CHECKPOINT_DIR, METHODS
from simulation.benchmarks.val_stage2_ablation.comparison.evaluate import (
    ETA, VALIDATION, WORK as COMPARISON_RUN, constrain_threads, write_json,
)
from simulation.benchmarks.val_stage2_ablation.comparison.figures import crosses_obstacle
from simulation.benchmarks.val_stage2_ablation.comparison.summarize import (
    ABA, ARMS, CLASSIC_VALIDATION, NEURAL_VALIDATION, NEW, STRICT, cache_path, read_arm,
)

HERE = Path(__file__).resolve().parent
WORK = Path("runs/val_paper_figures")
MODE = "dynamic_partial"
UNEVEN = "uneven_planner"
HYBRID = "t_hybrid_astar_smooth"
ASTAR = "neural_astar_spline"
DET = ARMS[1][0]
CFM = ARMS[5][0]
DDIM = ARMS[7][0]
OURS = VALIDATION.METHODS[16]
K1 = VALIDATION.METHODS[1]
UNEVEN_RECORD = HERE.parent / "val_baselines/uneven_curvature" / "records" / f"{MODE}.json"
ASTAR_RECORD = CLASSIC_VALIDATION / "records" / f"{ASTAR}_{MODE}.json"
HYBRID_RECORD = CLASSIC_VALIDATION / "records" / f"{HYBRID}_{MODE}.json"
CHECKPOINT = Path("runs/stage2_hybrid/step_15000.pth")

# Three cases retain both native paths. The fourth includes a search failure
# and a collision on a spline that passes the curvature and stability limits.
SCENES = (
    ("env000033", 3),
    ("env000054", 6),
    ("env000084", 4),
    ("env000098", 2),
)
PLOT_METHODS = (OURS, HYBRID, UNEVEN, ASTAR, DET, DDIM)
FLAGS = ("found", "clear_ok", "forb_ok", "stab_ok", "curv_1p6_ok", "yaw_ok",
         "endpoint_position_ok", STRICT)
MEASUREMENTS = ("peak_curvature", "min_stability_margin", "path_length_m")


def pmf_record(tag, count):
    source = cache_path(tag, MODE, NEW)
    result = VALIDATION.read(source)
    if (result["split"], result["mode"], result["mask_seed"]) != ("val", MODE, VALIDATION.SEED):
        raise ValueError(f"Wrong validation protocol in {source}")
    arm, = (arm for arm in result["arms"] if (arm["name"], arm["count"]) == (NEW, count))
    if Path(arm["checkpoint"]) != CHECKPOINT:
        raise ValueError(f"Wrong checkpoint in {source}")
    return arm["records"], str(source)


def neural_record(index, tag, reference):
    method, _, count, checkpoint = ARMS[index]
    if tag == "screen":
        path = NEURAL_VALIDATION / "records" / f"cuda_{MODE}_{index:02d}_{method}.json"
    else:
        path = COMPARISON_RUN / f"cuda_{index:02d}_{MODE}.json"
    _, default_checkpoint, nfe = METHODS[method]
    return read_arm(path, reference, method,
                    neural_options=(checkpoint or CHECKPOINT_DIR / default_checkpoint, "cuda", count, nfe))


def screen_records():
    ours = pmf_record("screen", 16)
    reference = ours[0]
    if list(map(VALIDATION.key, reference)) != ABA.task_keys()["screen"]:
        raise ValueError("Hybrid replay reference differs from the frozen classic-baseline task list")
    return {
        OURS: ours,
        HYBRID: read_arm(HYBRID_RECORD, reference, HYBRID),
        UNEVEN: read_arm(UNEVEN_RECORD, reference, UNEVEN),
        ASTAR: read_arm(ASTAR_RECORD, reference, ASTAR),
        DET: neural_record(1, "screen", reference),
        DDIM: neural_record(7, "screen", reference),
    }


def planner_arguments(method):
    devices = {OURS: "cuda", DET: "cuda", DDIM: "cuda", ASTAR: "cpu"}
    checkpoints = {OURS: str(CHECKPOINT), ASTAR: FOREST_CHECKPOINT, DET: ARMS[1][3]}
    return SimpleNamespace(
        mask_mode=MODE, mask_seed=VALIDATION.SEED, p_mask=1.0,
        device=devices.get(method), checkpoint=checkpoints.get(method),
        num_candidates=16 if method in (OURS, DDIM) else 1,
        guidance_step=ETA if method == DDIM else None,
    )


def verify_replay(saved, audit):
    exact = (*FLAGS, "failure_reason", "start", "goal", "observation", "mask_mode",
             "curvature_source", "gate_passed_count")
    for field in exact:
        if saved.get(field) != audit.get(field):
            raise ValueError(f"{saved['method']} {VALIDATION.key(saved)}: {field} "
                             f"{saved.get(field)!r} → {audit.get(field)!r}")
    if audit["found"]:
        for field in MEASUREMENTS:
            if not np.isclose(saved[field], audit[field], rtol=1e-4, atol=1e-4):
                raise ValueError(f"{saved['method']} {VALIDATION.key(saved)}: {field} "
                                 f"{saved[field]} → {audit[field]}")


def scene_obstacles(task, terrain):
    static = task.visible_obstacle_mask & (np.asarray(terrain["obstacle_mask"]) > .5)
    return static, task.visible_obstacle_mask & ~static


def main():
    constrain_threads()
    records = screen_records()
    indexed = {method: {VALIDATION.key(row): row for row in rows} for method, (rows, _) in records.items()}
    if any(not indexed[OURS][key][STRICT] for key in SCENES):
        raise ValueError("Every selected scene must pass Strict 1.6 at Gate@16")

    WORK.mkdir(parents=True, exist_ok=True)
    scenes = []
    for key in SCENES:
        task = VALIDATION.task_for(key, MODE)
        view = task.planner_view()
        terrain = VALIDATION.load_environment(VALIDATION.DATA / "val" / key[0])
        _, extra = scene_obstacles(task, terrain)
        methods = {}
        for method in PLOT_METHODS:
            print(f"Replaying {key[0]}/path_{key[1]} · {method}", flush=True)
            plan = _plan_one(method, view, planner_arguments(method))
            audit = score_plan(method, task, plan, 0.0, MODE)
            verify_replay(indexed[method][key], audit)
            path = plan["path"] if audit["found"] else None
            methods[method] = {
                **{field: audit.get(field) for field in (*FLAGS, *MEASUREMENTS, "failure_reason",
                                                         "curvature_source", "gate_passed_count")},
                "xy": path[:, :2].tolist() if path is not None else None,
                "hits_added_obstacle": crosses_obstacle(path, extra) if path is not None else None,
            }
        scenes.append(dict(environment=key[0], path_id=key[1], observation=task.mask_metadata,
                           methods=methods))
        print(f"Verified {key[0]}/path_{key[1]}", flush=True)
    write_json(WORK / "replays.json", dict(split="val", mode=MODE, seed=VALIDATION.SEED,
               sources={method: source for method, (_, source) in records.items()},
               scenes=scenes), indent=2)


if __name__ == "__main__":
    main()
