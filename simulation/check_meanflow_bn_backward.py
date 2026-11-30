"""Check whether endpoint BN updates alter earlier MeanFlow backward, no steps."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from simulation.run_forest_stage1_overfit import load_fixed_batch
import posterior_pipeline as p


ROOT = Path(__file__).resolve().parents[1]


def pair_stats(first, second, names):
    norm1 = norm2 = diff = dot = 0.
    groups = {}
    largest = []
    for name, a, b in zip(names, first, second):
        if a is None and b is None:
            continue
        if a is None: a = torch.zeros_like(b)
        if b is None: b = torch.zeros_like(a)
        a, b = a.double(), b.double()
        n1, n2 = float(a.square().sum()), float(b.square().sum())
        dd, ab = float((a-b).square().sum()), float((a*b).sum())
        norm1 += n1; norm2 += n2; diff += dd; dot += ab
        group = 'map_encoder' if name.startswith('map_fe_block') else 'other'
        totals = groups.setdefault(group, dict(first_squared_norm=0., second_squared_norm=0., squared_difference=0.))
        totals['first_squared_norm'] += n1
        totals['second_squared_norm'] += n2
        totals['squared_difference'] += dd
        largest.append(dict(parameter=name, relative_difference=(dd/max(n2, 1e-30))**.5,
                            absolute_difference_norm=dd**.5))
    for totals in groups.values():
        totals['relative_difference'] = (totals['squared_difference']/max(totals['second_squared_norm'], 1e-30))**.5
    return dict(first_norm=norm1**.5, second_norm=norm2**.5,
        relative_difference=(diff/max(norm2, 1e-30))**.5,
        cosine=dot/max((norm1*norm2)**.5, 1e-30), groups=groups,
        largest_parameter_differences=sorted(largest, key=lambda r:r['absolute_difference_norm'], reverse=True)[:8])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    batch, tasks = load_fixed_batch()
    file = ROOT/'data/path_meanflow_forest_constrained_20261022/stage1_best.pth'
    saved = torch.load(file, map_location='cpu', weights_only=False)
    original_state = saved['model_state_dict']
    model = p.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
    model.use_gradient_checkpoint = True
    original_functional_call = p.functional_call
    def isolated_call(module, state, *args, **kwargs):
        state = {key: value.clone() if ('running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key)
                 else value for key, value in state.items()}
        return original_functional_call(module, state, *args, **kwargs)
    results, gradients = {}, {}
    params = tuple(model.parameters())
    names = [name for name, _ in model.named_parameters()]
    for mode in ('current', 'isolated_meanflow_buffers', 'no_endpoint_bn_update'):
        model.load_state_dict(original_state, strict=True)
        model.train()
        if mode == 'no_endpoint_bn_update':
            for layer in model.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.track_running_stats = False
        else:
            for layer in model.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.track_running_stats = True
        before = {key: value.clone() for key, value in model.named_buffers()
                  if 'running_mean' in key or 'running_var' in key}
        torch.manual_seed(20261023)
        torch.cuda.manual_seed_all(20261023)
        fn = isolated_call if mode == 'isolated_meanflow_buffers' else original_functional_call
        with patch('posterior_pipeline.functional_call', new=fn):
            loss, terms = p.prior_transport_loss(model, batch, 'cuda',
                generator=torch.Generator(device='cuda').manual_seed(20261023),
                endpoint_curvature_weight=0.)
            grad = torch.autograd.grad(loss, params, allow_unused=True)
        gradients[mode] = [None if g is None else g.detach().cpu() for g in grad]
        results[mode] = dict(total_loss=float(loss.detach()), flow_loss=float(terms['flow']),
            endpoint_loss=float(terms['endpoint']),
            changed_bn_buffers=sum(not torch.equal(value, before[key]) for key, value in model.named_buffers() if key in before))
        print(json.dumps(dict(mode=mode, **results[mode])), flush=True)
        del loss, terms, grad
        torch.cuda.empty_cache()
    for value in results.values():
        assert abs(value['total_loss']-results['current']['total_loss']) < 1e-6, results
    comparisons = dict(
        current_vs_isolated=pair_stats(gradients['current'], gradients['isolated_meanflow_buffers'], names),
        no_bn_update_vs_isolated=pair_stats(gradients['no_endpoint_bn_update'], gradients['isolated_meanflow_buffers'], names))
    model.load_state_dict(original_state, strict=True)
    payload = dict(evidence_label='read_only_same_forward_gradient_audit', optimizer_updates=0,
        checkpoint=str(file), tasks=tasks, modes=results, comparisons=comparisons,
        note='No model files changed. Diagnostic isolation only, not a production fix or training run.')
    (args.output_dir/'backward.json').write_text(json.dumps(payload, indent=2)+'\n')
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == '__main__':
    main()
