"""Recheck the fitted Stage 1 targets on the frozen 91 training views."""
import argparse
import csv
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from scipy.interpolate import BSpline

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'baselines/evaluation_results/terrain_route_choice'
EXPOSURE = RESULTS / 'forest_mask_exposure_20261124_v1'
FOREST = ROOT / 'data/forest_hab_15_9_9p1_yaw_v5_20261104/train'
TARGET_CACHE = ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/target_cache_yaw_v5/train'


def admitted():
    with (EXPOSURE / 'training_views.csv').open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['stage'] == 'stage1' and r['loaded'] == 'True']
    assert len(rows) == len({r['environment'] for r in rows}) == 91
    return rows


def replay_targets(directory):
    # Use the historical loader and cached target in a fresh interpreter.
    source = runpy.run_path(str(EXPOSURE / 'audit.py'))
    import dataLoader_dit as frozen
    from bspline_utils import create_bspline_basis_matrix
    from geometry.constrained_training import RejectedTarget

    prior = source['PRIOR']
    assert Path(frozen.__file__).resolve() == prior / 'source_snapshot/dataLoader_dit.py'
    np.random.seed(20260821)
    envs = json.loads((prior / 'stage1_method.json').read_text())['train_environments']
    dataset = frozen.UnevenPathDataLoader(
        envs, str(FOREST), compute_stability_map=False, use_precomputed_stability=True,
        compute_stability_if_missing=False, include_mask=True, partial_observation=True,
        mask_seed=20260821, mask_source='uav', mask_mode='stage1_demo_valid', p_mask=.5,
        dynamic_mask_noise=False, encode_path_coordinates=True,
        constrained_target_cache=prior / 'target_cache_yaw_v5/train',
    )
    for row in admitted():
        idx = int(row['dataset_index'])
        ei, pi = dataset.indexDict[idx]
        assert (envs[ei], pi) == (row['environment'], int(row['path_id']))
        with patch('geometry.constrained_training.fit_constrained_path', side_effect=RuntimeError('unexpected cache miss')):
            sample = dataset.get_item(idx, mask_variant=0, return_mask_metadata=True)
        assert not isinstance(sample, RejectedTarget)
        assert all(str(v) == row[k] for k, v in source['measure'](sample).items())
        rep = dataset._path_representation
        controls = rep.decode_control_points(sample['path_coordinates'], sample['start_pose'], sample['goal_pose'])[0]
        _, knots = create_bspline_basis_matrix(rep.dense_points, rep.num_control_points, rep.degree)
        spline = BSpline(knots, controls.numpy().astype(float), rep.degree)
        ref = sample['dense_target_trajectory'][:, :2].numpy()
        assert np.max(np.linalg.norm(spline(np.linspace(0., 1., len(ref))) - ref, axis=1)) < 5e-5
        np.savez(directory / f'{idx}.npz', controls=controls.numpy(), knots=knots, degree=rep.degree,
                 mask=sample['mask'].numpy(), physical_start=sample['physical_start_pose'].numpy(),
                 physical_goal=sample['physical_goal_pose'].numpy(),
                 expected_yaw=sample['trajectory'][[0,-1], 2].numpy())
        dataset.env_static_cache.clear()
    assert dataset._constrained_target_cache.fits == 0 and dataset._constrained_target_cache.hits == 91


def curvature_metrics(spline, fine, environment, path_id):
    u = np.unique(np.r_[fine, np.linspace(0., 1., 1001)])
    first, second = spline.derivative()(u), spline.derivative(2)(u)
    speed = np.linalg.norm(first, axis=1)
    curvature = np.abs(first[:,0]*second[:,1] - first[:,1]*second[:,0]) / speed**3
    maximum = float(curvature.max())
    with np.load(TARGET_CACHE / environment / f'path_{path_id}.npz') as cached:
        metrics = json.loads(str(cached['metrics'].item()))
    return dict(dense_max_abs_curvature=maximum, dense_curvature_ok=maximum <= 1.6 + 1e-6,
                admission_max_curvature=max(metrics['max_curvature'],metrics['production_max_curvature']))


def score(directory, output):
    from baselines.audit_terrain_constraint_attribution import yaw_margin
    from baselines.run_forest_required_detours import sample_parameters, write_csv
    from dataLoader_dit import STABILITY_MAP_SEMANTIC_VERSION, trajectory_is_allowed
    from map_config import MAP_CONFIG, CANONICAL_MAP_CONFIG, SAFETY_COST_CONFIG

    with (RESULTS / 'constraint_attribution_20261124_v1/forest19.csv').open() as handle:
        prev = {r['environment']: r for r in csv.DictReader(handle) if r['method'] == 'target'}
    n_checked = 0
    reports = []
    for row in admitted():
        env = row['environment']
        idx = int(row['dataset_index'])
        with np.load(FOREST / env / 'stability_map_yaw_v5.npz') as cache:
            assert str(cache['semantic_version'].item()) == STABILITY_MAP_SEMANTIC_VERSION
            assert np.allclose(cache['map_bounds'], MAP_CONFIG.bounds)
            field = cache['cost_map']
        record = dict(environment=env, path_id=int(row['path_id']), dataset_index=idx)
        with np.load(directory / f'{idx}.npz') as view:
            sp = BSpline(view['knots'], view['controls'].astype(float), int(view['degree']))
            start, goal = map(torch.from_numpy, [view['physical_start'], view['physical_goal']])
            for tag, step in [('025', .025), ('0125', .0125)]:
                param = sample_parameters(sp, step)
                xy, dxy = sp(param), sp.derivative()(param)
                assert np.linalg.norm(dxy, axis=1).min() > 1e-8
                yaw = np.arctan2(dxy[:,1], dxy[:,0])
                f = trajectory_is_allowed(xy, view['mask'], bounds=CANONICAL_MAP_CONFIG.bounds,
                                          resolution=CANONICAL_MAP_CONFIG.resolution)
                m = yaw_margin(xy, yaw, start, goal, field)
                record[f'mask_ok_{tag}'] = bool(f)
                record[f'min_margin_{tag}'] = m
                record[f'stability_ok_{tag}'] = (m > SAFETY_COST_CONFIG.hard_stability_margin_meters)
            angular_error = yaw[[0,-1]] - view['expected_yaw']
            record['max_endpoint_yaw_error_rad'] = float(np.abs(np.arctan2(np.sin(angular_error),np.cos(angular_error))).max())
            record.update(curvature_metrics(sp, param, env, record['path_id']))
        if env in prev:
            ref = prev[env]
            assert int(ref['path_id']) == record['path_id']
            assert (ref['xy_mask_ok'] == 'True') == record['mask_ok_025']
            for tag in ['025','0125']:
                np.testing.assert_allclose(record[f'min_margin_{tag}'], float(ref[f'min_yaw_v5_margin_{tag}']), atol=1e-5, rtol=0)
            n_checked += 1
        reports.append(record)
    assert n_checked == 19
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, reports)
    print('n', len(reports), 'overlap', n_checked, 'max_endpoint_tangent_error_rad',
          max(r['max_endpoint_yaw_error_rad'] for r in reports), flush=True)
    for tag in ['025','0125']:
        print(tag, 'F', sum(r[f'mask_ok_{tag}'] for r in reports), 'S', sum(r[f'stability_ok_{tag}'] for r in reports),
              'FS',sum(r[f'mask_ok_{tag}'] and r[f'stability_ok_{tag}'] for r in reports),
              'min_margin',min(r[f'min_margin_{tag}'] for r in reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-to', type=Path)
    parser.add_argument('--output', type=Path, default=RESULTS / 'forest_joint_exposure_20261124_v1/targets.csv')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replay_to:
        replay_targets(args.replay_to)
    else:
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, '-m', 'baselines.audit_forest_admitted_targets', '--replay-to', temp], check=True)
            score(Path(temp), args.output)
