"""Replay saved forest training paths against independent 2D mask and SE(2) tilt fields."""
import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline

from baselines.run_forest_required_detours import name, sample_parameters
from baselines.run_route_choice_pair import write_csv
from dataLoader_dit import _trajectory_mask_pixel_sequence, STABILITY_MAP_SEMANTIC_VERSION
from geometry.canonicalization import canonicalize_map, decanonicalize_trajectory
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, CANONICAL_MAP_CONFIG, SAFETY_COST_CONFIG
from path_inputs import erode_mask_for_vehicle
from uav_mask import generate_uav_observation_layers

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "baselines/evaluation_results/terrain_route_choice/forest_required_detours_20261124_v1"
FOREST = ROOT / "data/forest_hab_15_9_9p1_yaw_v5_20261104/train"
METHODS = ("chord", "target", "stage1", "stage2")


def training_layers(view, task, start, goal):
    mask = view["mask"].astype(bool)
    # The 19 selected tasks all have no path/map source mask, and use augmented Stage 1 views.
    sample = canonicalize_map(torch.ones(1, *MAP_CONFIG.map_shape), start, goal,
                              source_bounds=MAP_CONFIG.bounds, output_bounds=CANONICAL_MAP_CONFIG.bounds,
                              output_size=mask.shape, normal_channels=None)
    domain = sample.valid_mask.squeeze(0).numpy() > .999
    observed, obstacle, metadata = generate_uav_observation_layers(
        mask.shape, view["dense_target_trajectory"], 20260821 + task["dataset_index"] * 1_000_003,
        bounds=CANONICAL_MAP_CONFIG.bounds, resolution=CANONICAL_MAP_CONFIG.resolution, p_mask=.5,
        vehicle_radius_m=SAFETY_COST_CONFIG.vehicle_radius_meters,
        endpoint_corridor_m=SAFETY_COST_CONFIG.endpoint_mask_corridor_meters, require_trajectory_clear=True,
    )
    assert metadata["mask_active"]
    observed_center = erode_mask_for_vehicle(observed).astype(bool)
    obstacle_free_center = erode_mask_for_vehicle(~obstacle).astype(bool)
    assert np.array_equal(domain & observed_center & obstacle_free_center, mask)
    assert np.array_equal(view["map"][3], mask)
    return dict(domain=domain, observed=observed, obstacle=obstacle,
                observed_center=observed_center, obstacle_free_center=obstacle_free_center)


def mask_sources(xy, layers):
    shape = layers["domain"].shape
    ij = _trajectory_mask_pixel_sequence(xy, shape, bounds=CANONICAL_MAP_CONFIG.bounds,
                                         resolution=CANONICAL_MAP_CONFIG.resolution)
    r, c = ij.T
    inside_canvas = (np.abs(xy) <= CANONICAL_MAP_CONFIG.half_extent).all()
    domain_hit = not inside_canvas or not layers["domain"][r, c].all()
    raw_unknown = not layers["observed"][r,c].all()
    raw_disk = layers["obstacle"][r,c].any()
    unknown_footprint = not layers["observed_center"][r,c].all()
    disk_footprint = not layers["obstacle_free_center"][r,c].all()
    return dict(xy_mask_ok=not (domain_hit or unknown_footprint or disk_footprint),
                outside_source_or_canvas=bool(domain_hit), enters_unobserved_cell=bool(raw_unknown),
                enters_synthetic_disk_cell=bool(raw_disk),
                footprint_reaches_unobserved=bool(unknown_footprint),
                footprint_reaches_synthetic_disk=bool(disk_footprint))


def yaw_margin(xy, yaw, start, goal, field):
    canonical = torch.tensor(np.column_stack([xy,yaw]), dtype=torch.float64)
    poses = decanonicalize_trajectory(canonical, start.double(), goal.double())
    inside = (poses[:,:2].abs() <= MAP_CONFIG.half_extent).all().item()
    if not inside:
        raise ValueError("Yaw field undefined beyond the physical raster")
    margin = _sample_cost_map_at_xy_yaw(poses[None,:,:2], poses[None,:,2], field,
                                        MAP_CONFIG.cost_map_info(), "cpu")[0]
    return float(margin.min())


def curves(task, view, method, step):
    if method == "chord":
        start, goal = view["start_pose"][:2], view["goal_pose"][:2]
        delta = goal - start
        xy = np.linspace(start,goal,1 + int(np.ceil(np.linalg.norm(delta) / step)))
        return xy, np.full(len(xy), np.arctan2(delta[1], delta[0]))
    source = "stage1" if method == "target" else method
    with np.load(ARCHIVE/"paths"/f"{source}_{name(task)}.npz") as saved:
        ctrl = view["expert_controls"] if method == "target" else saved["canonical_controls"]
        curve = BSpline(saved["knots"], ctrl.astype(float), int(saved["degree"]))
        u = sample_parameters(curve, step)
        d = curve.derivative()(u)
        xy = curve(u)
        assert np.linalg.norm(d,axis=1).min() > 1e-8
        if step == .025 and method != "target":
            assert np.allclose(saved["scored_xy"], xy, rtol=0., atol=1e-8)
    return xy, np.arctan2(d[:,1],d[:,0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    tasks = json.loads((ARCHIVE / "selection.json").read_text())["tasks"]
    with (ARCHIVE / "results.csv").open() as f:
        original = {(r["environment"],int(r["path_id"]),r["method"]):r["mask_ok"]=="True" for r in csv.DictReader(f)}
    rows = []
    for task in tasks:
        folder = FOREST / task["environment"]
        with (folder/f"path_{task['path_id']}.p").open("rb") as handle:
            path_info = pickle.load(handle)
            assert "mask" not in path_info
            start, goal = torch.as_tensor(np.asarray(path_info["path"])[[0,-1],:3], dtype=torch.float32)
        with (folder/"map.p").open("rb") as handle:
            assert "mask" not in pickle.load(handle)
        with np.load(folder/"stability_map_yaw_v5.npz") as cache:
            assert str(cache["semantic_version"].item()) == STABILITY_MAP_SEMANTIC_VERSION
            assert np.allclose(cache["map_bounds"], MAP_CONFIG.bounds)
            field = cache["cost_map"]
        with np.load(ARCHIVE / "inputs" / (name(task) + ".npz")) as view:
            back = decanonicalize_trajectory(torch.tensor(view["trajectory"]), start, goal)
            assert torch.allclose(back[:,:2], torch.tensor(path_info["path"][:,:2], dtype=torch.float32), atol=3e-5)
            layers = training_layers(view, task, start, goal)
            for method in METHODS:
                xy, yaw = curves(task, view, method, .025)
                hits = mask_sources(xy,layers)
                assert hits["xy_mask_ok"] == original[task["environment"],task["path_id"],method]
                m = yaw_margin(xy,yaw,start,goal,field)
                finer_xy,finer_yaw = curves(task, view, method, .0125)
                finer = yaw_margin(finer_xy,finer_yaw,start,goal,field)
                stable = m > SAFETY_COST_CONFIG.hard_stability_margin_meters
                assert stable == (finer > SAFETY_COST_CONFIG.hard_stability_margin_meters)
                rows.append(dict(environment=task["environment"], path_id=task["path_id"], method=method, **hits,
                                 se2_tilt_ok=stable, xy_and_se2_ok=hits["xy_mask_ok"] and stable,
                                 min_yaw_v5_margin_025=m, min_yaw_v5_margin_0125=finer))
    summary = {}
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        counts = {k:sum(r[k] for r in subset) for k in [*hits,"se2_tilt_ok","xy_and_se2_ok"]}
        counts["traces"] = len(subset)
        counts["reaches_unobserved_only"] = sum(r["footprint_reaches_unobserved"] and
            not r["footprint_reaches_synthetic_disk"] for r in subset)
        counts["reaches_disk_only"] = sum(r["footprint_reaches_synthetic_disk"] and
            not r["footprint_reaches_unobserved"] for r in subset)
        counts["reaches_both"] = sum(r["footprint_reaches_synthetic_disk"] and
            r["footprint_reaches_unobserved"] for r in subset)
        summary[method] = counts
    opt.output.mkdir(parents=True, exist_ok=False)
    write_csv(opt.output/"forest19.csv",rows)
    (opt.output/"forest19.json").write_text(json.dumps(dict(
        methods=summary, source_archive=str(ARCHIVE.relative_to(ROOT)),
        field="World yaw-v5 SE(2) ESDF, strictly positive. Marginal over all original selected paths.",
        mask="Original canonical 2D vehicle-center mask; regenerated raw UAV scan and disk components.",
        conditional_stability="xy_and_se2_ok / xy_mask_ok, undefined when xy_mask_ok==0",
        sampling="Curves at 0.025 m; checked SE(2) pass/fail again at 0.0125 m. Chord uses its own tangent.",
        draws=0, masks_reproduced=len(tasks), selected_for="training views: chord violates XY, fitted target passes XY",
        ), indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
