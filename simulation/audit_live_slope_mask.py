"""Rescore fixed 100-task paths when deriving the yaw field from measured ground normals."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from baselines.common import evaluate_xy_path
from path_meanflow.physics.stability_map import compute_world_map_yaw_bins
from path_meanflow.config import MAP_CONFIG
from simulation.live_planning import live_stability_field, load_live_crop


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "simulation/diagnostics/neural_vs_pmf_yaw_v5_20261124"
GRID = ROOT / "simulation/ros_ws/runtime/forest_hab_teb100_repeat3_20261103"
DEFAULT_OUTPUT = ROOT / "baselines/evaluation_results/terrain_route_choice/live_field_fix_20261124_v1"
SOURCES = {
    "new_stage1_cpu": None,
    "new_stage2_cpu": None,
    "neural_astar_saved__new_rule": "neural_astar",
    "old_saved_stage2__new_rule": "path_meanflow",
}
TOL = 1e-5


def read_json(path):
    return json.loads(path.read_text())


def paths_for(method, baseline, specs):
    if baseline is None:
        with np.load(ARCHIVE / f"{method}_paths.npz") as data:
            paths = data["path"]
        if len(paths) != len(specs):
            raise ValueError(f"Missing paths in {method}")
        yield from paths
    else:
        for spec in specs:
            plan = read_json(GRID / "plans" / baseline / f"task_{spec['task_id']:03d}.json")
            np.testing.assert_allclose(plan["start"], spec["start"])
            np.testing.assert_allclose(plan["goal"], spec["goal"])
            if not plan["found"]:
                raise ValueError(f"Missing archived path: {method} {spec['task_id']}")
            yield np.asarray(plan["path"])


def score_set(method, baseline, specs, layers, old_field, new_field):
    records = {row["path_id"]: row for row in read_json(ARCHIVE / f"{method}.json")["records"]}
    rows = []
    for spec, path in zip(specs, paths_for(method, baseline, specs)):
        task_id = spec["task_id"]
        frozen = records[task_id]
        assert frozen["found"] and np.isfinite(path).all()
        task = SimpleNamespace(mask=layers["mask"], start=np.asarray(spec["start"], dtype=np.float32),
                               goal=np.asarray(spec["goal"], dtype=np.float32), cost_map=old_field)
        old = evaluate_xy_path(path, task)
        task.cost_map = new_field
        new = evaluate_xy_path(path, task)
        for field in ("finite_ok", "forbidden_region_ok", "stability_ok"):
            assert old[field] == frozen[field], (method, task_id, field)
        for field in ("finite_ok", "forbidden_region_ok"):
            assert old[field] == new[field], (method, task_id, field)
        assert old["finite_ok"]
        f, s0, s1 = old["forbidden_region_ok"], old["stability_ok"], new["stability_ok"]
        archive_error = abs(frozen["min_stability_margin"] - old["min_stability_margin"])
        if archive_error > TOL:
            raise ValueError(f"{method} task {task_id}: old margin error {archive_error}")
        rows.append(dict(method=method, task_id=task_id, forbidden_pass=f, old_s=s0, new_s=s1,
                         old_fs=f and s0, new_fs=f and s1,
                         old_margin=old["min_stability_margin"], new_margin=new["min_stability_margin"],
                         archive_margin_error=archive_error))
    deltas = np.array([r["new_margin"] - r["old_margin"] for r in rows])
    summary = dict(tasks=len(rows), found=len(rows), median_margin_delta=float(np.median(deltas)),
                   margin_decreased=int((deltas < -TOL).sum()), margin_increased=int((deltas > TOL).sum()),
                   largest_margin_drop=float(-min(deltas)), max_archive_margin_error=max(
                       r["archive_margin_error"] for r in rows))
    for field in ("forbidden_pass", "old_s", "new_s", "old_fs", "new_fs"):
        summary[field] = sum(r[field] for r in rows)
    for metric in ("s", "fs"):
        for direction, oldval, newval in (("lost", True, False), ("gained", False, True)):
            summary[f"{metric}_{direction}_ids"] = [
                r["task_id"] for r in rows if r[f"old_{metric}"] == oldval and r[f"new_{metric}"] == newval]
    return rows, summary


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = args.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    layers = load_live_crop(GRID / "frozen_grid.npz")
    specs = read_json(ARCHIVE / "manifest.json")["tasks"]
    assert len(specs) == len({s["task_id"] for s in specs}) == 100
    with np.load(ARCHIVE / "new_stability_map.npz") as data:
        old_labels, old_field = data["yaw_labels"], data["cost_map"]
    # The archived field was derived from normals filled with flat ground under obstacles.
    replay_labels = compute_world_map_yaw_bins(*np.moveaxis(layers["normals"], -1, 0),
                                               yaw_bins=MAP_CONFIG.yaw_bins).numpy()
    np.testing.assert_array_equal(old_labels, replay_labels)
    new_labels, new_field = live_stability_field(layers)
    changed = old_labels != new_labels
    field_delta = new_field - old_field
    free = layers["mask"] > 0.5
    known = np.linalg.norm(layers["terrain_normals"], axis=-1) > 0
    field_changed = np.max(np.abs(field_delta), axis=-1) > TOL
    summary = dict(
        original_fields=str((ARCHIVE / "new_stability_map.npz").relative_to(ROOT)),
        original_map=str((GRID / "frozen_grid.npz").relative_to(ROOT)),
        original_tasks=str((ARCHIVE / "manifest.json").relative_to(ROOT)),
        scope="fixed paths and tasks from one historical simulator map; no new plans or navigation",
        denominator="100 archived finite paths per method; identical task poses, vehicle-center mask, evaluation samples and zero hard margin",
        tolerance=TOL, field=dict(
            grid_xy=list(free.shape), yaw_bins=new_labels.shape[-1], free_xy=int(free.sum()),
            missing_slope_xy=int((~known).sum()), label_changed_xy=int(changed.any(-1).sum()),
            label_changed_known_xy=int((changed.any(-1) & known).sum()),
            label_changed_unknown_xy=int((changed.any(-1) & ~known).sum()),
            label_changed_free_xy=int((changed.any(-1) & free).sum()),
            label_lost_pose_bins=int((old_labels > new_labels).sum()),
            label_gained_pose_bins=int((old_labels < new_labels).sum()),
            field_changed_xy=int(field_changed.sum()), field_changed_free_xy=int((field_changed & free).sum()),
            max_abs_field_delta_free=float(np.abs(field_delta[free]).max())), methods={})
    rows = []
    for method, baseline in SOURCES.items():
        scored, counts = score_set(method, baseline, specs, layers, old_field, new_field)
        rows.extend(scored)
        summary["methods"][method] = counts
        print(method, counts["old_s"], counts["new_s"], counts["old_fs"], counts["new_fs"], flush=True)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "paths.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
