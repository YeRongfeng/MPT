"""Same-source endpoint gradient controls, no parameter updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simulation.diagnose_stage1_loss_directions import (
    alignment, bn_buffers, cpu_grad, restore_bn, scale_grad, scaled_sum,
)
from simulation.run_forest_stage1_overfit import load_fixed_batch, EVAL_SEED, ROOT, PRIOR
import posterior_pipeline as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    batch, tasks = load_fixed_batch()
    prior_diagnosis = json.loads((ROOT/'simulation/diagnostics/stage1_loss_directions_20261026/diagnosis.json').read_text())
    models = dict(full_stage1=PRIOR,
        bn_fixed_after500=ROOT/'simulation/diagnostics/stage1_bn_training_comparison_20261026/fixed_isolated_bn_final.pth')
    result = {}
    for name, file in models.items():
        saved = torch.load(file, map_location='cpu', weights_only=False)
        model = p.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        del saved
        model.use_gradient_checkpoint = True
        params = tuple(model.parameters())
        stats = bn_buffers(model)
        start, goal = p.normalize_poses(batch['start_pose'], batch['goal_pose'], model.coordinate_scale, 'cuda')
        one, zero = torch.ones(8, device='cuda'), torch.zeros(8, device='cuda')
        model.eval()
        source = torch.randn(64, 22, 2, device='cuda',
            generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED)).reshape(8, 8, 22, 2)[:, 0]
        state = model(batch['map'], source, one, zero, start, goal)
        deploy = (model.project_zero_sum(state)-batch['path_coordinates']).square().mean()
        deploy_grad = cpu_grad(deploy, params)
        del state, deploy
        means, losses = {}, {}
        for mode in ('training', 'no_dropout_batch_bn', 'no_dropout_running_bn'):
            losses[mode] = []
            for draw in range(8):
                restore_bn(model, stats)
                torch.manual_seed(20261026+draw)
                torch.cuda.manual_seed_all(20261026+draw)
                if mode == 'training':
                    model.train()
                else:
                    model.eval()
                    if mode == 'no_dropout_batch_bn':
                        for layer in model.modules():
                            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                                layer.train()
                source = model.project_zero_sum(torch.randn(8, 22, 2, device='cuda',
                    generator=torch.Generator(device='cuda').manual_seed(20261026+draw)))
                state = model(batch['map'], source, one, zero, start, goal)
                endpoint = (model.project_zero_sum(state)-batch['path_coordinates']).square().mean()
                value = float(endpoint.detach())
                key = 'endpoint' if mode == 'training' else f'endpoint_{mode}'
                expected = prior_diagnosis['models'][name]['gradient']['draws'][draw]['losses'][key]
                # The earlier quiet controls ran under no_grad; gradient-enabled
                # attention can select different CUDA kernels at float32 precision.
                assert np.isclose(value, expected, rtol=1e-4, atol=1e-6), (name, mode, draw, value, expected)
                grad = cpu_grad(.25*endpoint, params)
                means[mode] = (scale_grad(grad, 1./8) if mode not in means else
                               scaled_sum(means[mode], grad, 1./8))
                losses[mode].append(value)
                del state, endpoint, grad
            print(json.dumps(dict(model=name, mode=mode, mean_endpoint_mse=float(np.mean(losses[mode])),
                gradient_vs_deploy=alignment(means[mode], deploy_grad))), flush=True)
        restore_bn(model, stats)
        assert all(torch.equal(dict(model.named_buffers())[key], value) for key, value in stats.items())
        result[name] = dict(mean_endpoint_mse={mode: float(np.mean(v)) for mode, v in losses.items()},
            mean_weighted_endpoint_gradient_vs_deploy={mode: alignment(g, deploy_grad) for mode, g in means.items()},
            noisy_vs_quiet_batch=alignment(means['training'], means['no_dropout_batch_bn']),
            quiet_batch_vs_quiet_running=alignment(means['no_dropout_batch_bn'], means['no_dropout_running_bn']))
        del model, means, deploy_grad
        torch.cuda.empty_cache()
    (args.output_dir/'gradients.json').write_text(json.dumps(dict(
        evidence_label='read_only_same_source_endpoint_dropout_bn_gradient_control',
        optimizer_updates=0, tasks=tasks, draws_per_model=8, models=result,
        deployment_reference='source_index0_per_task_of_the_frozen64_source_probe',
        note='Training mode reproduces prior branch diagnostic losses before comparison; no training or hyperparameter change.'),
        indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
