"""Read-only checkpoint diagnosis, not model selection or a training run."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from geometry.constrained_training import rejection_reasons
from grad_optimizer import trajectory_validity_metrics
from map_config import CANONICAL_MAP_CONFIG, MAP_CONFIG
import posterior_pipeline as p


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'data/path_meanflow_forest_constrained_20261022/target_cache'
MAP_IDS = [0, 14, 28, 42, 57, 71, 85, 99]


def select_tasks():
    selected = []
    for split in ('train', 'val'):
        for number in MAP_IDS:
            env = f'env{number:06d}'
            files = sorted((CACHE/split/env).glob('path_*.npz'), key=lambda f: int(f.stem.split('_')[-1]))
            for file in files:
                with np.load(file, allow_pickle=False) as saved:
                    metrics = json.loads(str(saved['metrics'].item()))
                if not rejection_reasons(metrics):
                    selected.append(dict(split=split, environment=env,
                                         path_id=int(file.stem.split('_')[-1])))
                    break
            else:
                raise RuntimeError(f'No previously admitted target in {split}/{env}')
    return selected


def validity(output):
    return trajectory_validity_metrics(output['physical_geometry']['position'], output['cost_map'],
        MAP_CONFIG.cost_map_info(), analytic_yaw=output['physical_geometry']['yaw'],
        analytic_curvature=output['physical_geometry']['curvature'],
        analytic_curvature_audit=output['curvature_audit'], mask=output['mask'],
        signed_mask_distance_map=output['signed_mask_distance'],
        mask_trajectory=output['geometry']['position'], mask_map_info=CANONICAL_MAP_CONFIG.cost_map_info(),
        start_pose=output['physical_start_pose'], goal_pose=output['physical_goal_pose'],
        condition_ids=output['condition_ids'])


@torch.no_grad()
def diagnostic(model, batch, seed):
    output = p._direct_cost_forward(model, batch, 'cuda', sources_per_context=8,
        source_generator=torch.Generator(device='cuda').manual_seed(seed))
    flags = validity(output)
    cs, cg = p.normalize_poses(batch['start_pose'], batch['goal_pose'], model.coordinate_scale, 'cuda')
    target = batch['path_coordinates'].to('cuda')
    target_geometry = model.evaluate_trajectory_state(target, cs, cg)
    position = output['geometry']['position'].reshape(1, 8, 200, 2)
    error = torch.linalg.vector_norm(position-target_geometry['position'][:, None], dim=-1)
    state_error = (output['state']-target.repeat_interleave(8, dim=0)).square().mean(dim=(1, 2))
    result = dict(
        **{key: float(flags[key].float().mean()) for key in
           ('strict_valid', 'forbidden_region_ok', 'stability_ok', 'curvature_ok', 'endpoint_yaw_ok')},
        state_mse_to_single_expert=float(state_error.mean()),
        corresponding_point_rmse_m=float(torch.sqrt(error.square().mean())),
        corresponding_point_max_m=float(error.max()),
        median_max_curvature=float(output['curvature_audit'].amax(dim=1).median()),
        source_spread_m=float(torch.linalg.vector_norm(position-position.mean(dim=1, keepdim=True), dim=-1).mean()))
    return result, output, target_geometry


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    tasks = select_tasks()
    manifest = dict(evidence_label='posthoc_train_validation_diagnostic_not_final_or_selection',
        tasks=tasks, sources=8, seed=20261023,
        admission_selection='first_cached_admitted_path_in_each_predeclared_map',
        modes=['complete', 'demo_valid', 'independent'], optimizer_updates=0,
        model_names=['old_stage1', 'constrained_stage1'], target_refitting_allowed=False)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    datasets = {}
    indices = {}
    for split in ('train', 'val'):
        for mode in ('complete', 'demo_valid', 'independent'):
            dataset, _ = p.make_partial_dataset(str(ROOT/'data/forest'), split,
                compute_stability_map=True, compute_stability_if_missing=False,
                mask_source='uav', mask_seed=20260821, p_mask=0. if mode == 'complete' else 1.,
                mask_mode='stage2_independent' if mode == 'independent' else 'stage1_demo_valid',
                environment_names=[f'env{i:06d}' for i in MAP_IDS], dynamic_mask_noise=False,
                constrained_target_cache=CACHE/split)
            datasets[split, mode] = dataset
            for task in [t for t in tasks if t['split'] == split]:
                key = (dataset.env_index[task['environment']], task['path_id'])
                indices[split, mode, task['environment']] = dataset.indexDict.index(key)
    # This task must never solve/refit targets or rewrite the training cache.
    with patch('geometry.constrained_training.fit_constrained_path',
               side_effect=AssertionError('Unexpected fit in read-only diagnosis')):
        items = {}
        for task in tasks:
            for mode in ('complete', 'demo_valid', 'independent'):
                item = datasets[task['split'], mode][indices[task['split'], mode, task['environment']]]
                assert not isinstance(item, p.RejectedTarget), (task, mode, item)
                items[task['split'], task['environment'], mode] = p.torch.utils.data.default_collate([item])
    model_paths = dict(old_stage1='data/path_meanflow_forest_hab_20261021/stage1_best.pth',
                       constrained_stage1='data/path_meanflow_forest_constrained_20261022/stage1_best.pth')
    results, perturbations, map_sensitivity = [], [], []
    for name, checkpoint_path in model_paths.items():
        model, _, checkpoint = p.load_model(ROOT/checkpoint_path, 'cuda')
        del checkpoint
        model.eval()
        for task_index, task in enumerate(tasks):
            for mode in ('complete', 'demo_valid', 'independent'):
                batch = items[task['split'], task['environment'], mode]
                row, output, target_geometry = diagnostic(model, batch, 20261023+task_index)
                results.append(dict(model=name, **task, mode=mode, **row))
                if mode == 'complete':
                    # Remove terrain information only; preserve mask, poses, and exact source.
                    flat_batch = dict(batch)
                    flat_map = batch['map'].clone()
                    allowed = batch['mask'][:, None] > .5
                    flat_normals = torch.zeros_like(flat_map[:, :3])
                    flat_normals[:, 2] = 1.
                    flat_map[:, :3] = torch.where(allowed, flat_normals, flat_map[:, :3])
                    flat_batch['map'] = flat_map
                    flat = p._direct_cost_forward(model, flat_batch, 'cuda', sources_per_context=8,
                        source=output['source'])
                    change = torch.linalg.vector_norm(flat['geometry']['position']-output['geometry']['position'], dim=-1)
                    map_sensitivity.append(dict(model=name, **task,
                        flat_terrain_mean_path_change_m=float(change.mean()),
                        flat_terrain_max_path_change_m=float(change.max())))
                    if name == 'constrained_stage1':
                        target = batch['path_coordinates'].to('cuda')
                        cs, cg = p.normalize_poses(batch['start_pose'], batch['goal_pose'], model.coordinate_scale, 'cuda')
                        direction = torch.randn((8, 22, 2), device='cuda',
                            generator=torch.Generator(device='cuda').manual_seed(20262023+task_index))
                        for sigma in (0., .001, .01, .03):
                            noisy = target+sigma*direction
                            geo = model.evaluate_trajectory_state(noisy, cs.repeat(8, 1), cg.repeat(8, 1))
                            k = model.audit_trajectory_state_curvature(noisy, cs.repeat(8, 1), cg.repeat(8, 1)).amax(dim=1)
                            dist = torch.linalg.vector_norm(geo['position']-target_geometry['position'], dim=-1)
                            perturbations.append(dict(**task, sigma=sigma,
                                curvature_pass=float((k <= 1.600001).float().mean()),
                                max_curvature_mean=float(k.mean()),
                                position_rmse_m=float(torch.sqrt(dist.square().mean()))))
            print(f'{name}: {task_index+1}/{len(tasks)} tasks', flush=True)
        del model
        torch.cuda.empty_cache()
    groups = []
    for name in model_paths:
        for split in ('train', 'val'):
            for mode in ('complete', 'demo_valid', 'independent'):
                rows = [r for r in results if r['model'] == name and r['split'] == split and r['mode'] == mode]
                groups.append(dict(model=name, split=split, mode=mode, tasks=len(rows), candidates=8*len(rows),
                    **{key: float(np.mean([r[key] for r in rows])) for key in (
                        'strict_valid', 'forbidden_region_ok', 'stability_ok', 'curvature_ok',
                        'state_mse_to_single_expert', 'corresponding_point_rmse_m', 'source_spread_m')}))
    jitter = [dict(sigma=sigma,
        curvature_pass=float(np.mean([r['curvature_pass'] for r in perturbations if r['sigma'] == sigma])),
        position_rmse_m=float(np.mean([r['position_rmse_m'] for r in perturbations if r['sigma'] == sigma])))
        for sigma in (0., .001, .01, .03)]
    sensitivity = [dict(model=name, split=split,
        mean_path_change_m=float(np.mean([r['flat_terrain_mean_path_change_m'] for r in map_sensitivity
                                         if r['model'] == name and r['split'] == split])))
        for name in model_paths for split in ('train', 'val')]
    payload = dict(manifest=manifest, groups=groups, jitter=jitter, map_sensitivity=sensitivity,
                   records=results, perturbation_records=perturbations)
    (args.output_dir/'diagnosis.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(groups=groups, jitter=jitter, map_sensitivity=sensitivity), indent=2), flush=True)


if __name__ == '__main__':
    main()
