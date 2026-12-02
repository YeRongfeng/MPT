"""Compare native model paths and fitted demonstrations on preidentified training masks."""
import argparse
import csv
import json
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
EXPOSURE = ROOT / "baselines/evaluation_results/terrain_route_choice/forest_mask_exposure_20261124_v1"
STEP = .025


def name(row):
    return f"{row['environment']}_p{row['path_id']}"


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_historical_views(out):
    # This phase runs in its own interpreter, matching the historical data loader
    # without changing the implementation imported for the model forward.
    historical = runpy.run_path(str(EXPOSURE / "audit.py"))
    from dataLoader_dit import UnevenPathDataLoader
    from geometry.constrained_training import RejectedTarget
    from dataLoader_dit import __file__ as loader_file

    prior, data = historical["PRIOR"], historical["DATA"]
    assert Path(loader_file).resolve() == prior / "source_snapshot/dataLoader_dit.py"
    envs = json.loads((prior / "stage1_method.json").read_text())["train_environments"]
    np.random.seed(20260821)
    dataset = UnevenPathDataLoader(envs, str(data / "train"), compute_stability_map=False,
                      use_precomputed_stability=True, compute_stability_if_missing=False,
                      include_mask=True, partial_observation=True, mask_seed=20260821, mask_source="uav",
                      mask_mode="stage1_demo_valid", p_mask=.5, dynamic_mask_noise=False,
                      encode_path_coordinates=True, constrained_target_cache=prior / "target_cache_yaw_v5/train")
    assert len(envs) == 100 and len(dataset.indexDict) == 10000
    selected = json.loads((out / "selection.json").read_text())["tasks"]
    with (EXPOSURE/"training_views.csv").open() as f:
        old = {int(r["dataset_index"]):r for r in csv.DictReader(f) if r["stage"]=="stage1"}
    for row in selected:
        idx = row["dataset_index"]
        ei, pi = dataset.indexDict[idx]
        assert envs[ei] == row["environment"] and pi == row["path_id"]
        with patch("geometry.constrained_training.fit_constrained_path", side_effect=RuntimeError("Unexpected cache miss")):
            sample = dataset.get_item(idx, mask_variant=0, return_mask_metadata=True)
        assert not isinstance(sample, RejectedTarget)
        values = historical["measure"](sample)
        assert values["chord_rejected_while_demo_ok"]
        assert all(str(values[k]) == old[idx][k] for k in values), (idx, values, old[idx])
        controls = dataset._path_representation.decode_control_points(sample["path_coordinates"], sample["start_pose"], sample["goal_pose"])[0]
        np.savez_compressed(out/"inputs"/(name(row)+".npz"),
                **{k:sample[k].numpy() for k in ("map", "mask", "start_pose", "goal_pose", "dense_target_trajectory", "trajectory")},
                expert_controls=controls.numpy(), expert_state=sample["path_coordinates"].numpy())
        dataset.env_static_cache.clear()
    assert dataset._constrained_target_cache.fits == 0 and dataset._constrained_target_cache.hits == len(selected)


def conditions(p, scale):
    pose = torch.as_tensor(p, dtype=torch.float32)
    return torch.stack((pose[0]/scale, pose[1]/scale, pose[2].cos(), pose[2].sin()))[None]


def audit(xy, mask):
    from dataLoader_dit import CANONICAL_OUTPUT_BOUNDS, CANONICAL_RESOLUTION, trajectory_is_allowed
    from dataLoader_dit import _trajectory_mask_pixel_sequence
    kw = dict(bounds=CANONICAL_OUTPUT_BOUNDS, resolution=CANONICAL_RESOLUTION)
    ok = trajectory_is_allowed(xy, mask, **kw)
    pixels = _trajectory_mask_pixel_sequence(xy, mask.shape, **kw)
    inside = (mask > .5)
    signed_center_dist = (distance_transform_edt(inside) - distance_transform_edt(~inside)) * CANONICAL_RESOLUTION
    return dict(mask_ok=bool(ok), min_signed_grid_center_distance_m=float(signed_center_dist[tuple(pixels.T)].min()),
                curve_max_chord_sample_step_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).max()))


def sample_parameters(spline, max_step_m=STEP):
    """Sample a native spline by arc length, always retaining its knots."""
    us = np.unique(np.r_[np.linspace(0., 1., 8193), spline.t])
    arc = cumulative_trapezoid(np.linalg.norm(spline.derivative()(us), axis=1), us, initial=0.)
    # An extra sample leaves room for numerical quadrature tolerance.
    desired = np.linspace(0., arc[-1], 2 + int(np.ceil(arc[-1] / max_step_m)))
    return np.unique(np.r_[np.interp(desired, arc, us), spline.t])


def sample_xy(ctrl, knots, degree):
    spline = BSpline(knots, ctrl.astype(float), degree)
    return spline(sample_parameters(spline))


def run(out):
    from baselines.check_route_choice_normals import CHECKPOINTS
    from bspline_utils import create_bspline_basis_matrix
    from deployment.inference import load_inference_model

    out.mkdir(parents=True, exist_ok=False)
    (out/"inputs").mkdir()
    (out/"paths").mkdir()
    with (EXPOSURE/"training_views.csv").open() as f:
        tasks = [dict(environment=r["environment"],path_id=int(r["path_id"]),dataset_index=int(r["dataset_index"]),
                      source_seed=20260831+int(r["dataset_index"])) for r in csv.DictReader(f)
                 if r["stage"]=="stage1" and r["loaded"]=="True" and r["chord_rejected_while_demo_ok"]=="True"]
    assert len(tasks) == len({t["dataset_index"] for t in tasks}) == 19
    contract = dict(tasks=tasks, rule="All 19 admitted Stage 1 training views in the frozen exposure audit with accepted demo and rejected input chord.",
                    weight_paths={k:str(v.relative_to(ROOT)) for k,v in CHECKPOINTS.items()},
                    conditioning="Original Stage 1 epoch-0 canonical tensor, variant 0, supplied unchanged to both stages.",
                    scope="Training-only mask component diagnostic on a selected subset",
                    main_metric="trajectory_is_allowed on maximum .025m arc step with native knots retained; fitted expert, direct chord, raw model.",
                    generation="One CPU pmf_onestep sample per checkpoint and task, noise seed = 20260831 + full dataset index",
                    clearance="Auxiliary signed distance between grid cell centers (m), sampled at touched cells; pass by trajectory_is_allowed.",
                    independent_layouts=False)
    (out/"selection.json").write_text(json.dumps(contract,indent=2)+"\n")
    subprocess.run([sys.executable,"-m","baselines.run_forest_required_detours","--collect-views","--output",str(out)],check=True)
    rows = []
    total = 0
    for stage, ckpt in CHECKPOINTS.items():
        model, _ = load_inference_model(ckpt,torch.device("cpu"))
        rep = model.trajectory_representation
        _, knots = create_bspline_basis_matrix(rep.dense_points,rep.num_control_points,rep.degree)
        for ti,t in enumerate(tasks):
            key = name(t)
            with np.load(out/"inputs"/(key+".npz")) as view:
                data,mask = torch.from_numpy(view["map"])[None], view["mask"]
                start,goal = view["start_pose"],view["goal_pose"]
                sc,gc = conditions(start,model.coordinate_scale),conditions(goal,model.coordinate_scale)
                noise = torch.randn(1,model.num_edges,2,generator=torch.Generator().manual_seed(t["source_seed"]))
                if stage=="stage1":
                    expert = sample_xy(view["expert_controls"],knots,rep.degree)
                    training_xy = view["dense_target_trajectory"][:,:2]
                    replay = BSpline(knots,view["expert_controls"],rep.degree)(np.linspace(0,1,len(training_xy)))
                    assert np.max(np.linalg.norm(replay-training_xy,axis=1)) < 5e-5
                    chord = np.linspace(start[:2],goal[:2],1+int(np.ceil(np.linalg.norm(goal[:2]-start[:2])/STEP)))
                    for method,xy in (("target",expert),("chord",chord)):
                        rows.append(dict(**t,method=method,**audit(xy,mask)))
                else:
                    with np.load(out/"paths"/("stage1_"+key+".npz")) as saved:
                        assert np.array_equal(saved["source_noise"],noise.numpy())
                with patch.object(model,"forward", wraps=model.forward) as observed, torch.no_grad():
                    state = model.sample(data,sc,gc,num_samples=1,num_steps=1,solver="pmf_onestep",
                                reconstruct_trajectory=False,source_noise=noise,return_residual=True)
                    geo = model.evaluate_trajectory_state(state,sc,gc)
                assert observed.call_count == 1
                assert torch.equal(observed.call_args.args[0],data) and torch.equal(torch.from_numpy(mask),data[0,3])
                total += observed.call_count
                ctrl = geo["control_points"][0].numpy()
                assert np.max(abs(ctrl[[0,-1]] - np.array([start[:2],goal[:2]]))) < 1e-5
                xy = sample_xy(ctrl,knots,rep.degree)
                rows.append(dict(**t,method=stage,**audit(xy,mask)))
                np.savez_compressed(out/"paths"/(stage+"_"+key+".npz"),native_state=state.numpy(),source_noise=noise.numpy(),
                                    canonical_controls=ctrl,knots=knots,degree=rep.degree,scored_xy=xy)
            if ti % 6 == 0: print(stage,ti+1,flush=True)
    assert total == 38
    assert max(r["curve_max_chord_sample_step_m"] for r in rows) < STEP + 1e-5
    write_csv(out/"results.csv",rows)
    records = {m:[r["mask_ok"] for r in rows if r["method"]==m] for m in ("chord","target","stage1","stage2")}
    paired = {"_".join(("s1pass" if a else "s1fail","s2pass" if b else "s2fail")):
              sum(x==a and y==b for x,y in zip(records["stage1"],records["stage2"]))
              for a in (False,True) for b in (False,True)}
    result = dict(model_forwards=total, tasks=len(tasks), mask_passes={m:sum(v) for m,v in records.items()},
                  paired_counts=paired, endpoint_conditions_and_noise_paired=True,
                  exactly_original_audit_loader_metrics_reproduced=True, historical_target_cache_writes=0)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--collect-views",action="store_true")
    opts=parser.parse_args()
    torch.set_num_threads(1)
    if opts.collect_views:
        load_historical_views(opts.output)
    else:
        run(opts.output)
