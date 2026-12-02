"""Confirm exploratory map-sensitivity finding across existing TRAIN maps."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import default_collate

import posterior_pipeline as pipeline
from geometry.constrained_training import RejectedTarget, rejection_reasons
from simulation.run_forest_stage1_overfit import ROOT, EVAL_SEED


def load_training_tasks():
    cache = ROOT/'data/path_meanflow_forest_constrained_20261022/target_cache/train'
    tasks = []
    for directory in sorted(cache.glob('env*')):
        for file in sorted(directory.glob('path_*.npz'),
                           key=lambda x: int(x.stem.split('_')[-1])):
            with np.load(file, allow_pickle=False) as saved:
                metrics = json.loads(str(saved['metrics'].item()))
            if not rejection_reasons(metrics):
                tasks.append(dict(environment=directory.name,
                                  path_id=int(file.stem.split('_')[-1])))
                break
    assert len(tasks) == 100
    batches = {}
    for name, probability in [('complete', 0.), ('partial', 1.)]:
        dataset, _ = pipeline.make_partial_dataset(str(ROOT/'data/forest'), 'train',
            compute_stability_map=False, compute_stability_if_missing=False,
            mask_seed=20260821, p_mask=probability, mask_mode='stage1_demo_valid',
            mask_source='uav', dynamic_mask_noise=False,
            environment_names=[t['environment'] for t in tasks],
            expected_environment_count=None, constrained_target_cache=cache)
        items = []
        with patch('geometry.constrained_training.fit_constrained_path',
                   new=lambda *a, **k: (_ for _ in ()).throw(AssertionError('No fitting allowed'))):
            for task in tasks:
                index = dataset.indexDict.index((dataset.env_index[task['environment']], task['path_id']))
                item = dataset[index]
                assert not isinstance(item, RejectedTarget), (task, item)
                items.append({k: item[k] for k in
                    ['map', 'mask', 'start_pose', 'goal_pose', 'path_coordinates']})
        assert dataset._constrained_target_cache.fits == 0
        batches[name] = default_collate(items)
    return tasks, batches


@torch.no_grad()
def evaluate(file, batches, source):
    checkpoint = torch.load(file, map_location='cpu', weights_only=False)
    model = pipeline.PathMeanFlowTransformer(**checkpoint['model_args']).to('cuda')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    del checkpoint
    model.eval()
    model.use_gradient_checkpoint = False
    before = {k: v.clone() for k, v in model.named_buffers()}
    results = {}
    for name, batch in batches.items():
        rows = []
        swapped = batch['map'].roll(1, 0)
        for begin in range(0, len(batch['map']), 4):
            end = begin+4
            image = batch['map'][begin:end].to('cuda')
            start, goal = pipeline.normalize_poses(batch['start_pose'][begin:end],
                batch['goal_pose'][begin:end], model.coordinate_scale, 'cuda')
            one, zero = torch.ones(len(start), device='cuda'), torch.zeros(len(start), device='cuda')
            args = (source[begin:end], one, zero, start, goal)
            original_state = model(image, *args)
            original = model.evaluate_trajectory_state(original_state, start, goal)['position']
            truth = model.evaluate_trajectory_state(batch['path_coordinates'][begin:end].to('cuda'),
                                                     start, goal)['position']
            swapped_state = model(swapped[begin:end].to('cuda'), *args)
            swapped_path = model.evaluate_trajectory_state(swapped_state, start, goal)['position']
            flat = image.clone()
            flat_normals = torch.zeros_like(flat[:, :3])
            flat_normals[:, 2] = 1.
            flat[:, :3] = torch.where(batch['mask'][begin:end, None].to('cuda')>.5,
                                     flat_normals, flat[:, :3])
            flat_state = model(flat, *args)
            flat_path = model.evaluate_trajectory_state(flat_state, start, goal)['position']
            quantities = dict(
                map_swap_rmse_m=(swapped_path-original).square().sum(-1).mean(-1).sqrt(),
                flatten_normals_rmse_m=(flat_path-original).square().sum(-1).mean(-1).sqrt(),
                original_error_rmse_m=(original-truth).square().sum(-1).mean(-1).sqrt(),
                swapped_error_rmse_m=(swapped_path-truth).square().sum(-1).mean(-1).sqrt(),
                flat_error_rmse_m=(flat_path-truth).square().sum(-1).mean(-1).sqrt())
            for index in range(len(start)):
                rows.append(dict(task=begin+index,
                                 **{k: float(v[index]) for k, v in quantities.items()}))
        results[name] = dict(records=rows, summary={k: dict(
            mean=float(np.mean([r[k] for r in rows])),
            median=float(np.median([r[k] for r in rows])),
            p95=float(np.percentile([r[k] for r in rows], 95)),
            maximum=float(np.max([r[k] for r in rows])))
            for k in rows[0] if k != 'task'},
            maps_with_swap_change_below_1cm=sum(r['map_swap_rmse_m']<.01 for r in rows))
    assert all(torch.equal(v, before[k]) for k, v in model.named_buffers())
    del model, before
    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    tasks, batches = load_training_tasks()
    source = torch.randn(len(tasks), 22, 2, device='cuda',
        generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    manifest = dict(evidence_label='train_only_confirmation_after_exploratory_probe',
        optimizer_updates=0, target_fits=0, maps=100, tasks=tasks,
        selection='first_admitted_cached_target_per_training_map_by_numeric_path_id',
        validation_or_final_access=False, source_seed=EVAL_SEED,
        source_draws_per_condition=1, context_batch_size=4,
        observation_modes=['complete', 'partial'],
        interventions=['replace_map_with_previous_real_training_task_map',
                       'flatten_visible_normals_preserve_mask_and_hidden_noise'],
        interpretation='Input sensitivity and matched-expert error, not planner feasibility or a training ablation.')
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    results = {}
    for name, file in [
        ('raw_fit_best', 'path_meanflow_forest_hab_20261021/stage1_best.pth'),
        ('previous_best', 'path_meanflow_forest_constrained_20261022/stage1_best.pth'),
        ('bn_fixed_best', 'path_meanflow_forest_bn_fixed_20261026/stage1_best.pth'),
        ('bn_fixed_last', 'path_meanflow_forest_bn_fixed_20261026/stage1_last.pth')]:
        result = evaluate(ROOT/'data'/file, batches, source)
        results[name] = result
        (args.output_dir/(name+'.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(model=name, results={k: {a: b for a, b in v.items()
            if a!='records'} for k, v in result.items()})), flush=True)
    (args.output_dir/'results.json').write_text(json.dumps(dict(manifest=manifest,
        models=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
