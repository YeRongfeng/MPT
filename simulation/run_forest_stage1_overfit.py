"""Bounded, train-only learnability probe: 500 single-target + 500 eight-target steps.

Both arms independently start from the same frozen Stage-1 best weights.
Conditions/targets are fixed, training sources are fresh, evaluation sources
are fixed and separate. No physical-loss addition, target repair, or final test.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import default_collate

from geometry.constrained_training import RejectedTarget, target_contract
from simulation.diagnose_forest_stage1_generation import validity
import posterior_pipeline as p


ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT/'data/path_meanflow_forest_constrained_20261022/stage1_best.pth'
TRAIN_SEED = 20261023
EVAL_SEED = 20271023
EVAL_STEPS = (0, 50, 100, 250, 500)
FIELDS = ('map', 'mask', 'start_pose', 'goal_pose', 'physical_start_pose',
          'physical_goal_pose', 'cost_map', 'path_coordinates')


def take_batch(batch, count):
    return {key: value[:count] for key, value in batch.items()}


@torch.no_grad()
def evaluate(model, batch, *, verify_target=False):
    was_training = model.training
    model.eval()
    conditions = len(batch['map'])
    repeats = 64//conditions
    output = p._direct_cost_forward(model, batch, 'cuda', sources_per_context=repeats,
        source_generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    flags = validity(output)
    start, goal = p.normalize_poses(output['start_pose'], output['goal_pose'], model.coordinate_scale, 'cuda')
    target = batch['path_coordinates'].repeat_interleave(repeats, dim=0)
    target_geometry = model.evaluate_trajectory_state(target, start, goal)
    displacement = output['geometry']['position']-target_geometry['position']
    point_error = torch.linalg.vector_norm(displacement, dim=-1)
    curvature = output['curvature_audit'].amax(dim=1)
    result = dict(conditions=conditions, sources_per_condition=repeats, candidates=conditions*repeats,
        coordinate_mse=float((output['state']-target).square().mean()),
        position_rmse_m=float(torch.sqrt(displacement.square().sum(dim=-1).mean())),
        per_path_max_deviation_p95_m=float(torch.quantile(point_error.amax(dim=1), .95)),
        first_derivative_rmse=float(torch.sqrt((output['geometry']['first_derivative']-
                                               target_geometry['first_derivative']).square().sum(dim=-1).mean())),
        second_derivative_rmse=float(torch.sqrt((output['geometry']['second_derivative']-
                                                target_geometry['second_derivative']).square().sum(dim=-1).mean())),
        max_curvature_median=float(curvature.median()),
        max_curvature_p95=float(torch.quantile(curvature, .95)),
        **{key: float(flags[key].float().mean()) for key in
           ('curvature_ok', 'stability_ok', 'forbidden_region_ok', 'endpoint_yaw_ok', 'strict_valid')})
    if verify_target:
        gt = dict(output, geometry=target_geometry,
            physical_geometry=p._decanonicalize_geometry(target_geometry,
                output['physical_start_pose'], output['physical_goal_pose']),
            curvature_audit=model.audit_trajectory_state_curvature(target, start, goal))
        target_flags = validity(gt)
        result['target_pass_rates'] = {key: float(target_flags[key].float().mean())
            for key in ('curvature_ok', 'stability_ok', 'forbidden_region_ok', 'endpoint_yaw_ok', 'strict_valid')}
        assert all(value == 1. for value in result['target_pass_rates'].values()), result['target_pass_rates']
    model.train(was_training)
    return result


def load_fixed_batch():
    previous = json.loads((ROOT/'simulation/diagnostics/forest_stage1_generation_diagnosis_20261023/manifest.json').read_text())
    tasks = [task for task in previous['tasks'] if task['split'] == 'train']
    assert len(tasks) == 8
    dataset, _ = p.make_partial_dataset(str(ROOT/'data/forest'), 'train',
        compute_stability_map=True, compute_stability_if_missing=False,
        mask_seed=20260821, p_mask=1., mask_mode='stage1_demo_valid',
        mask_source='uav', dynamic_mask_noise=False,
        environment_names=[task['environment'] for task in tasks], expected_environment_count=None,
        constrained_target_cache=ROOT/'data/path_meanflow_forest_constrained_20261022/target_cache/train')
    items = []
    with patch('geometry.constrained_training.fit_constrained_path',
               side_effect=AssertionError('Overfit probe must reuse existing targets')):
        for task in tasks:
            index = dataset.indexDict.index((dataset.env_index[task['environment']], task['path_id']))
            item = dataset[index]
            assert not isinstance(item, RejectedTarget), (task, item)
            items.append({key: item[key] for key in FIELDS})
    assert dataset._constrained_target_cache.fits == 0
    return {key: value.to('cuda') for key, value in default_collate(items).items()}, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.is_available(), 'This approved probe requires GPU'
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    manifest = dict(evidence_label='train_only_overfit_diagnostic_not_validation_or_final',
        prior_checkpoint=str(PRIOR), initialization='same_best_weights_independently_for_each_arm',
        prior_optimizer_reused=False, tasks=tasks, fixed_conditions=True, fixed_mask_noise=True,
        mask_seed=20260821, p_mask=1., mask_mode='stage1_demo_valid',
        training_sources='fresh_gaussian_each_update', train_seed=TRAIN_SEED,
        evaluation_sources='held_fixed_across_evaluations_separate_from_training_rng', eval_seed=EVAL_SEED,
        arms=dict(single_target=500, eight_targets=500), total_update_cap=1000,
        evaluation_steps=EVAL_STEPS, batch_size=8, learning_rate=1e-4,
        optimizer='AdamW', weight_decay=1e-4, grad_clip_norm=1.,
        objective='unchanged_flow_plus_0p25_endpoint_mse', endpoint_curvature_weight=0.,
        target_contract=target_contract(), production_or_dataset_modified=False)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    shutil.copy2(__file__, args.output_dir/'probe_source.py')
    history, summaries = [], {}
    for arm, conditions in (('single_target', 1), ('eight_targets', 8)):
        torch.manual_seed(TRAIN_SEED)
        torch.cuda.manual_seed_all(TRAIN_SEED)
        model, model_args, checkpoint = p.load_model(PRIOR, 'cuda')
        assert checkpoint['demo_target_semantics'] == target_contract()['semantic_version']
        del checkpoint
        torch.cuda.empty_cache()
        # Match the original gradient-checkpoint setting; eval still disables it.
        model.use_gradient_checkpoint = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        fixed = take_batch(batch, conditions)
        train_batch = {key: value.repeat_interleave(8, dim=0) for key, value in fixed.items()} if conditions == 1 else fixed
        generator = torch.Generator(device='cuda').manual_seed(TRAIN_SEED)
        started = time.perf_counter()
        initial = evaluate(model, fixed, verify_target=True)
        record = dict(arm=arm, update=0, evaluation=initial)
        history.append(record)
        with (args.output_dir/'history.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False)+'\n')
        print(json.dumps(record), flush=True)
        model.train()
        for update in range(1, 501):
            optimizer.zero_grad(set_to_none=True)
            loss, terms = p.prior_transport_loss(model, train_batch, 'cuda', generator=generator,
                                                endpoint_curvature_weight=0.)
            assert terms['used_examples'] == 8 and terms['invalid_demo_curvature'] == 0
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f'{arm} step {update}: nonfinite loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError(f'{arm} step {update}: nonfinite gradient')
            optimizer.step()
            if update % 25 == 0:
                print(json.dumps(dict(arm=arm, update=update, loss=float(loss.detach()),
                    flow=float(terms['flow']), endpoint=float(terms['endpoint']),
                    grad_norm=float(norm), elapsed_seconds=time.perf_counter()-started)), flush=True)
            if update in EVAL_STEPS:
                metrics = evaluate(model, fixed)
                record = dict(arm=arm, update=update, evaluation=metrics)
                history.append(record)
                with (args.output_dir/'history.jsonl').open('a') as f:
                    f.write(json.dumps(record, allow_nan=False)+'\n')
                print(json.dumps(record), flush=True)
        summaries[arm] = dict(initial=initial, final=metrics, optimizer_updates=500,
            seconds=time.perf_counter()-started)
        p.save_checkpoint(args.output_dir/f'{arm}_final.pth', model, model_args,
            stage='train_only_overfit_diagnostic', optimizer_updates=500, resume_capable=False,
            source_checkpoint=str(PRIOR), diagnostic_manifest=manifest, final_metrics=metrics)
        del model, optimizer
        torch.cuda.empty_cache()
    (args.output_dir/'summary.json').write_text(json.dumps(dict(manifest=manifest, arms=summaries), indent=2, allow_nan=False)+'\n')
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
