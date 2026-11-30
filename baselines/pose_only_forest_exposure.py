"""Evaluate the frozen forest representation's zero-state curve on its admitted training views."""

import argparse
import csv
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.interpolate import BSpline

from baselines.run_forest_required_detours import EXPOSURE, sample_parameters, write_csv


def run(output):
    snapshot = runpy.run_path(str(EXPOSURE / "audit.py"))
    from bspline_utils import create_bspline_basis_matrix
    from dataLoader_dit import UnevenPathDataLoader, STABILITY_MAP_SEMANTIC_VERSION, trajectory_is_allowed
    from geometry.canonicalization import decanonicalize_trajectory
    from grad_optimizer import _sample_cost_map_at_xy_yaw
    from map_config import MAP_CONFIG, SAFETY_COST_CONFIG
    from dataLoader_dit import __file__ as loader_file

    torch.set_num_threads(1)
    prior, data = snapshot["PRIOR"], snapshot["DATA"]
    assert Path(loader_file).resolve() == prior / "source_snapshot/dataLoader_dit.py"
    envs = json.loads((prior / "stage1_method.json").read_text())["train_environments"]
    dataset = UnevenPathDataLoader(
        envs, str(data / "train"), compute_stability_map=False, use_precomputed_stability=True,
        compute_stability_if_missing=False, include_mask=True, partial_observation=True,
        mask_seed=20260821, mask_source="uav", mask_mode="stage1_demo_valid", p_mask=.5,
        dynamic_mask_noise=False, encode_path_coordinates=True,
        constrained_target_cache=prior / "target_cache_yaw_v5/train",
    )
    rep = dataset._path_representation
    _, knots = create_bspline_basis_matrix(rep.dense_points, rep.num_control_points, rep.degree)
    mask_args = dict(bounds=snapshot["CANONICAL_OUTPUT_BOUNDS"], resolution=snapshot["CANONICAL_RESOLUTION"])
    rows = []
    with (EXPOSURE / "training_views.csv").open() as handle:
        admitted = [r for r in csv.DictReader(handle) if r["stage"] == "stage1" and r["loaded"] == "True"]
    for record in admitted:
        i = int(record["dataset_index"])
        env_i, path_i = dataset.indexDict[i]
        assert (envs[env_i], path_i) == (record["environment"], int(record["path_id"]))
        with patch("geometry.constrained_training.fit_constrained_path", side_effect=RuntimeError("Cache miss")):
            sample = dataset.get_item(i, mask_variant=0, return_mask_metadata=True)
        for key, value in snapshot["measure"](sample).items():
            assert str(value) == record[key], (i, key)
        start, goal = sample["start_pose"], sample["goal_pose"]
        physical_start, physical_goal = sample["physical_start_pose"], sample["physical_goal_pose"]
        controls = rep.decode_control_points(torch.zeros(22, 2), start, goal)[0].numpy()
        spline = BSpline(knots, controls.astype(float), rep.degree)
        u = np.unique(np.r_[sample_parameters(spline, .0125), np.linspace(0., 1., 1001)])
        xy, d, dd = spline(u), spline.derivative()(u), spline.derivative(2)(u)
        speed = np.linalg.norm(d, axis=1)
        yaw = np.arctan2(d[:, 1], d[:, 0])
        pose = decanonicalize_trajectory(torch.from_numpy(np.c_[xy, yaw]), physical_start.double(), physical_goal.double())
        endpoints = torch.stack([physical_start, physical_goal]).double().numpy()
        pose_end = pose.numpy()[[0, -1]]
        position_error = float(np.linalg.norm(pose_end[:, :2] - endpoints[:, :2], axis=1).max())
        errors = pose_end[:, 2] - endpoints[:, 2]
        yaw_error = float(np.abs(np.arctan2(np.sin(errors), np.cos(errors))).max())
        # This curve has its requested endpoint tangents by construction.
        assert position_error < 3e-5 and yaw_error < 3e-5, (i, position_error, yaw_error)
        with np.load(data / "train" / record["environment"] / "stability_map_yaw_v5.npz") as field:
            assert str(field["semantic_version"].item()) == STABILITY_MAP_SEMANTIC_VERSION
            assert np.allclose(field["map_bounds"], MAP_CONFIG.bounds)
            on_map = bool(torch.all(pose[:, :2].abs() <= MAP_CONFIG.half_extent))
            margin = float(_sample_cost_map_at_xy_yaw(
                pose[None, :, :2], pose[None, :, 2], field["cost_map"], MAP_CONFIG.cost_map_info(), "cpu"
            ).min()) if on_map else None
        regular = bool(speed.min() > 1e-8)
        k_max = float(np.max(np.abs(d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / speed**3)) if regular else None
        f = bool(trajectory_is_allowed(xy, sample["mask"].numpy(), **mask_args))
        s = bool(on_map and margin > SAFETY_COST_CONFIG.hard_stability_margin_meters)
        k = bool(regular and k_max <= SAFETY_COST_CONFIG.curvature_limit + 1e-6)
        rows.append(dict(environment=record["environment"], path_id=path_i, dataset_index=i,
                         on_map=on_map, endpoint_position_error_m=position_error, endpoint_yaw_error_rad=yaw_error,
                         regular=regular, mask_ok=f, stability_ok=s, curvature_ok=k, mask_and_stability=f and s,
                         joint_ok=f and s and k, min_stability_margin=margin, max_abs_curvature=k_max))
        dataset.env_static_cache.clear()
    assert len(rows) == 91 and dataset._constrained_target_cache.fits == 0 and dataset._constrained_target_cache.hits == 91
    counts = {key: sum(r[key] for r in rows) for key in (
        "on_map", "regular", "mask_ok", "stability_ok", "curvature_ok", "mask_and_stability", "joint_ok")}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "pose_only.csv", rows)
    summary = dict(tasks=len(rows), model_forwards=0, reference="frozen 26-control canonical_source_mean with zero 22x2 state",
                   max_endpoint_position_error_m=max(r["endpoint_position_error_m"] for r in rows),
                   max_endpoint_tangent_error_rad=max(r["endpoint_yaw_error_rad"] for r in rows), counts=counts)
    with (output / "pose_only.json").open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
