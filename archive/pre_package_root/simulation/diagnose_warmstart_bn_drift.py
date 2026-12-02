"""Separate effects of learned weights and BN running stats, zero updates."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

import posterior_pipeline as pipeline
from stage1_diagnostics import make_fixed_training_probe, evaluate_fixed_training_probe

ROOT = Path(__file__).resolve().parents[1]
BN_FIELDS = {'running_mean', 'running_var', 'num_batches_tracked'}


def load_weights(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    return saved['model_state_dict'], saved['model_args']


def set_bn(model, state):
    with torch.no_grad():
        for name, value in model.named_buffers():
            if name.rsplit('.', 1)[-1] in BN_FIELDS:
                value.copy_(state[name].to(value.device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    run = ROOT/'data/path_meanflow_forest_map_warmstart_20261027'
    dataset, _ = pipeline.make_partial_dataset(str(ROOT/'data/forest'), 'train',
        mask_seed=20260821, p_mask=.5, mask_source='uav', dynamic_mask_noise=False,
        constrained_target_cache=run/'target_cache/train')
    with patch('geometry.constrained_training.fit_constrained_path',
               new=lambda *a, **k: (_ for _ in ()).throw(AssertionError('No fitting allowed'))):
        probe = make_fixed_training_probe(dataset, seed=20340821)
    assert probe['tasks'] == json.loads((run/'training_probe.json').read_text())['tasks']
    history = [json.loads(line) for line in (run/'training_probe_history.jsonl').read_text().splitlines()]
    initial, model_args = load_weights(ROOT/'data/path_meanflow_forest_constrained_20261022/stage1_best.pth')
    model = pipeline.PathMeanFlowTransformer(**model_args).to('cuda')
    model.eval()
    model.use_gradient_checkpoint = False
    model.load_state_dict(initial, strict=True)
    baseline = evaluate_fixed_training_probe(model, probe, 'cuda')
    for key in ['position_rmse_m', 'coordinate_mse', 'map_swap_mean_path_rmse_m']:
        assert math.isclose(baseline[key], history[0]['metrics'][key], rel_tol=2e-5, abs_tol=1e-6)
    results = {}
    # These are already closed, immutable epoch snapshots, not actively written last/best.
    for epoch in [1, 2, 3]:
        weights, _ = load_weights(run/f'stage1_epoch_{epoch:03d}.pth')
        model.load_state_dict(weights, strict=True)
        actual = evaluate_fixed_training_probe(model, probe, 'cuda')
        set_bn(model, initial)
        old_statistics = evaluate_fixed_training_probe(model, probe, 'cuda')
        model.load_state_dict(initial, strict=True)
        set_bn(model, weights)
        statistics_only = evaluate_fixed_training_probe(model, probe, 'cuda')
        recorded = next(row['metrics'] for row in history
                        if row['phase']=='epoch_end' and row['epoch']==epoch-1)
        for key in ['position_rmse_m', 'coordinate_mse', 'map_swap_mean_path_rmse_m']:
            assert math.isclose(actual[key], recorded[key], rel_tol=2e-5, abs_tol=1e-6), (epoch, key)
        result = dict(trained_weights_trained_bn=actual,
                      trained_weights_initial_bn=old_statistics,
                      initial_weights_trained_bn=statistics_only)
        results[f'epoch_{epoch}'] = result
        (args.output_dir/f'epoch_{epoch}.json').write_text(json.dumps(result, indent=2)+'\n')
        print(epoch, json.dumps({name: {key:value[key] for key in
              ['position_rmse_m','curvature_ok_rate_1p6','curvature_ok_rate_2p1']}
              for name,value in result.items()}), flush=True)
        del weights
    payload = dict(evidence_label='fixed_train_probe_zero_update_weight_BN_factorial_diagnostic',
        optimizer_updates=0, protected_final_access=False, training_parameters_changed=False,
        tasks=probe['tasks'], candidates=64, baseline=baseline, results=results,
        limitation='Mixing weights/stats can create feature-distribution mismatch. This is a mechanism diagnostic, not a repair or full offline evaluation.')
    (args.output_dir/'results.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    main()
