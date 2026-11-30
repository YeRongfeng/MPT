"""Check the original Stage 1 exposure audit's straight chords on their physical terrain."""
import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from baselines.audit_terrain_constraint_attribution import FOREST
from baselines.run_forest_required_detours import EXPOSURE, write_csv
from dataLoader_dit import STABILITY_MAP_SEMANTIC_VERSION
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG


def score_chord(record):
    folder = FOREST / record["environment"]
    with (folder / f"path_{record['path_id']}.p").open("rb") as handle:
        poses = np.asarray(pickle.load(handle)["path"], dtype=np.float64)[[0, -1], :3]
    with np.load(folder / "stability_map_yaw_v5.npz") as cache:
        assert cache["semantic_version"].item() == STABILITY_MAP_SEMANTIC_VERSION
        np.testing.assert_allclose(cache["map_bounds"], MAP_CONFIG.bounds)
        field = cache["cost_map"]
    start, goal = poses[:, :2]
    delta = goal - start
    length = np.linalg.norm(delta)
    assert length > 0 and np.abs(poses[:, :2]).max() < MAP_CONFIG.half_extent
    yaw = np.arctan2(delta[1], delta[0])
    error = np.abs(np.arctan2(np.sin(yaw - poses[:, 2]), np.cos(yaw - poses[:, 2])))
    heading = bool(error[0] <= SAFETY_COST_CONFIG.start_yaw_tolerance_rad and
                   error[1] <= SAFETY_COST_CONFIG.goal_yaw_tolerance_rad)
    margins = []
    for step in (.025, .0125):
        xy = np.linspace(start, goal, 1 + int(np.ceil(length / step)))
        samples = _sample_cost_map_at_xy_yaw(xy[None], np.full((1, len(xy)), yaw), field,
                                             MAP_CONFIG.cost_map_info(), "cpu")
        margins.append(float(samples.min()))
    hard_margin = SAFETY_COST_CONFIG.hard_stability_margin_meters
    stable = margins[1] > hard_margin
    assert stable == (margins[0] > hard_margin), record["environment"]
    mask_ok = record["chord_ok"] == "True"
    return dict(environment=record["environment"], path_id=int(record["path_id"]),
                dataset_index=int(record["dataset_index"]), chord_world_yaw_rad=float(yaw),
                mask_ok=mask_ok, stability_ok=stable, mask_and_stability_ok=mask_ok and stable,
                min_margin_at_025=margins[0], min_margin_at_0125=margins[1],
                start_tangent_error_rad=float(error[0]), goal_tangent_error_rad=float(error[1]),
                endpoint_headings_ok=heading, mask_stability_headings_ok=mask_ok and stable and heading)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    torch.set_num_threads(1)
    with (EXPOSURE / "training_views.csv").open() as handle:
        selected = [r for r in csv.DictReader(handle) if r["stage"] == "stage1"]
    rows = [score_chord(r) for r in selected if r["loaded"] == "True"]
    prior_path = EXPOSURE.parent / "constraint_attribution_20261124_v1/forest19.csv"
    with prior_path.open() as handle:
        previous = {(r["environment"], int(r["path_id"])): r for r in csv.DictReader(handle)
                    if r["method"] == "chord"}
    overlap = set()
    for row in rows:
        key = (row["environment"], row["path_id"])
        if key in previous:
            old = previous[key]
            assert row["mask_ok"] == (old["xy_mask_ok"] == "True")
            assert row["stability_ok"] == (old["se2_tilt_ok"] == "True")
            np.testing.assert_allclose(row["min_margin_at_0125"], float(old["min_yaw_v5_margin_0125"]),
                                       atol=1e-5, rtol=0)
            overlap.add(key)
    assert overlap == previous.keys()
    groups = Counter((r["mask_ok"], r["stability_ok"]) for r in rows)
    summary = dict(sampled=len(selected), admitted=len(rows), overlap_verified=len(overlap),
                   mask_pass_stable=groups[True, True], mask_pass_unstable=groups[True, False],
                   mask_fail_stable=groups[False, True], mask_fail_unstable=groups[False, False],
                   both_endpoint_headings_pass=sum(r["endpoint_headings_ok"] for r in rows),
                   mask_stability_and_headings_pass=sum(r["mask_stability_headings_ok"] for r in rows),
                   mask_source=str(EXPOSURE / "training_views.csv"),
                   terrain="Cached world-frame yaw-v5 ESDF at the straight chord's geometric tangent; strictly positive.",
                   spacing_m=[.025, .0125])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "chords.csv", rows)
    with (out / "chords_summary.json").open("x") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
