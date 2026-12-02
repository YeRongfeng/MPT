"""Bounded BN-backward ablation: same eight train tasks, 500 steps per arm.

The legacy buffer-sharing behavior is reproduced in this diagnostic process
only. Production loss, data, and prior checkpoints are never overwritten.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import torch

from geometry.constrained_training import target_contract
from simulation.run_forest_stage1_overfit import (
    EVAL_SEED, EVAL_STEPS, PRIOR, ROOT, TRAIN_SEED, evaluate, load_fixed_batch,
)
import posterior_pipeline as p


BN_STATISTICS = {'running_mean', 'running_var', 'num_batches_tracked'}


def legacy_call(functional_call, module, state, *args, **kwargs):
    """Restore the old shared BN buffers only for the diagnostic control arm."""
    shared = {name: value for name, value in module.named_buffers()
              if name.rsplit('.', 1)[-1] in BN_STATISTICS}
    return functional_call(module, {**state, **shared}, *args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.is_available(), 'This approved comparison requires GPU'
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    manifest = dict(
        evidence_label='paired_train_only_bn_ablation_not_validation_or_final',
        prior_checkpoint=str(PRIOR), tasks=tasks,
        initialization='same_frozen_best_weights_independently',
        prior_optimizer_reused=False,
        arms={'legacy_shared_bn': 500, 'fixed_isolated_bn': 500},
        total_optimizer_update_cap=1000, batch_size=8,
        optimizer='AdamW', learning_rate=1e-4, weight_decay=1e-4,
        grad_clip_norm=1., gradient_checkpoint=True,
        objective='unchanged_flow_plus_0p25_endpoint_mse',
        endpoint_curvature_weight=0., endpoint_probability=.25,
        derivative_clip=[-5., 5.],
        mask_seed=20260821, p_mask=1., mask_mode='stage1_demo_valid',
        fixed_condition_and_mask=True, target_contract=target_contract(),
        train_seed=TRAIN_SEED, training_sources='fresh_gaussian_each_update',
        eval_seed=EVAL_SEED, evaluation_steps=EVAL_STEPS,
        evaluation='same_8_train_conditions_x8_heldout_fixed_sources_1NFE',
        selection='fixed_500_step_endpoints_no_best_checkpoint_selection',
        independent_repeated_training_seeds=1,
        resource='one_local_RTX2060_GPU_sequential_arms',
        production_modified_by_this_run=False,
    )
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    shutil.copy2(__file__, args.output_dir/'comparison_source.py')
    shutil.copy2(ROOT/'posterior_pipeline.py', args.output_dir/'posterior_pipeline_snapshot.py')
    original_call = p.functional_call
    summaries = {}
    first_gradients = {}
    first_losses = {}
    initial_metrics = None

    def record(value):
        with (args.output_dir/'history.jsonl').open('a') as log:
            log.write(json.dumps(value, allow_nan=False)+'\n')
        print(json.dumps(value, allow_nan=False), flush=True)

    for arm in manifest['arms']:
        # Reset before model construction as well as the per-step source/time
        # generator, matching the previous overfit probe's random sequence.
        torch.manual_seed(TRAIN_SEED)
        torch.cuda.manual_seed_all(TRAIN_SEED)
        model, model_args, saved = p.load_model(PRIOR, 'cuda')
        assert saved['demo_target_semantics'] == target_contract()['semantic_version']
        del saved
        torch.cuda.empty_cache()
        model.use_gradient_checkpoint = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        generator = torch.Generator(device='cuda').manual_seed(TRAIN_SEED)
        started = time.perf_counter()
        initial = evaluate(model, batch, verify_target=True)
        if initial_metrics is None:
            initial_metrics = initial
        else:
            assert initial == initial_metrics, 'Different initialization/evaluation between arms'
        record(dict(arm=arm, update=0, evaluation=initial))
        context = (patch('posterior_pipeline.functional_call',
                         new=lambda *a, **kw: legacy_call(original_call, *a, **kw))
                   if arm == 'legacy_shared_bn' else nullcontext())
        model.train()
        with context:
            for update in range(1, 501):
                optimizer.zero_grad(set_to_none=True)
                loss, terms = p.prior_transport_loss(
                    model, batch, 'cuda', generator=generator,
                    endpoint_curvature_weight=0.,
                )
                assert terms['used_examples'] == 8 and terms['invalid_demo_curvature'] == 0
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'{arm} step{update}: nonfinite loss')
                loss.backward()
                if update == 1:
                    first_losses[arm] = float(loss.detach())
                    first_gradients[arm] = torch.cat([
                        param.grad.detach().flatten().cpu()
                        for name, param in model.named_parameters()
                        if name.startswith('map_fe_block') and param.grad is not None
                    ])
                    if arm == 'fixed_isolated_bn':
                        assert abs(first_losses[arm]-first_losses['legacy_shared_bn']) < 1e-6
                        assert not torch.allclose(first_gradients[arm],
                                                  first_gradients['legacy_shared_bn'])
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError(f'{arm} step{update}: nonfinite gradient')
                optimizer.step()
                if update % 25 == 0:
                    record(dict(arm=arm, update=update, training=dict(
                        loss=float(loss.detach()), flow=float(terms['flow']),
                        endpoint=float(terms['endpoint']), grad_norm=float(norm)),
                        elapsed_seconds=time.perf_counter()-started))
                if update in EVAL_STEPS:
                    metrics = evaluate(model, batch)
                    record(dict(arm=arm, update=update, evaluation=metrics))
        summaries[arm] = dict(initial=initial, final=metrics, optimizer_updates=500,
                              seconds=time.perf_counter()-started)
        p.save_checkpoint(args.output_dir/f'{arm}_final.pth', model, model_args,
            stage='train_only_bn_backward_ablation', diagnostic_manifest=manifest,
            optimizer_updates=500, resume_capable=False, source_checkpoint=str(PRIOR),
            final_metrics=metrics)
        (args.output_dir/'partial_summary.json').write_text(
            json.dumps(summaries, indent=2, allow_nan=False)+'\n')
        del model, optimizer
        torch.cuda.empty_cache()

    old, fixed = first_gradients['legacy_shared_bn'], first_gradients['fixed_isolated_bn']
    first_step = dict(losses=first_losses,
        map_gradient_relative_difference=float(torch.linalg.vector_norm(old-fixed)/
                                              torch.linalg.vector_norm(fixed)))
    summary = dict(manifest=manifest, arms=summaries, first_step_treatment_check=first_step)
    (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
