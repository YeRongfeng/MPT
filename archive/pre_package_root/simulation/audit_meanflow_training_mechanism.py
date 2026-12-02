"""Read-only training-mechanism audit. No optimizer or buffer updates."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jvp

from simulation.run_forest_stage1_overfit import load_fixed_batch, take_batch, EVAL_SEED
from simulation.diagnose_forest_stage1_generation import validity
import posterior_pipeline as p


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def normalization_mode(model, batch_statistics):
    states = [(m, m.training) for m in model.modules()]
    bns = [(m, m.track_running_stats) for m in model.modules()
           if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    model.eval()
    if batch_statistics:
        for module, _ in bns:
            module.track_running_stats = False
            module.train()
    try:
        yield len(bns)
    finally:
        for module, track in bns:
            module.track_running_stats = track
        for module, training in states:
            module.training = training


@torch.no_grad()
def forward_metrics(model, batch, batch_statistics):
    with normalization_mode(model, batch_statistics) as bn_count:
        output = p._direct_cost_forward(model, batch, 'cuda', sources_per_context=8,
            source_generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
        flags = validity(output)
        start, goal = p.normalize_poses(output['start_pose'], output['goal_pose'], model.coordinate_scale, 'cuda')
        target = batch['path_coordinates'].repeat_interleave(8, dim=0)
        gt = model.evaluate_trajectory_state(target, start, goal)
        difference = output['geometry']['position']-gt['position']
        result = dict(batch_norm_layers=bn_count, conditions=len(batch['map']), candidates=8*len(batch['map']),
            coordinate_mse=float((output['state']-target).square().mean()),
            position_rmse_m=float(torch.sqrt(difference.square().sum(dim=-1).mean())),
            **{key: float(flags[key].float().mean()) for key in
               ('curvature_ok', 'stability_ok', 'forbidden_region_ok', 'strict_valid')})
        return result, output['state'].cpu()


def jvp_statistics(model, batch, draws=16):
    model.eval()
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    start, goal = p.normalize_poses(batch['start_pose'], batch['goal_pose'], model.coordinate_scale, 'cuda')
    target = batch['path_coordinates']
    gen = torch.Generator(device='cuda').manual_seed(20361023)
    rows = []
    fd = None
    for index in range(draws):
        source = torch.randn(target.shape, device='cuda', generator=gen)
        t1, t2 = model.sample_timesteps(8, 'cuda', gen), model.sample_timesteps(8, 'cuda', gen)
        t, r = torch.maximum(t1, t2), torch.minimum(t1, t2)
        endpoint = torch.rand(8, device='cuda', generator=gen) < .25
        t, r = torch.where(endpoint, 1., t), torch.where(endpoint, 0., r)
        z = (1-t[:, None, None])*target+t[:, None, None]*source
        v = source-target
        def u_fn(z, t, r):
            output = functional_call(model, {**params, **buffers},
                                    (batch['map'], z, t, r, start, goal))
            return (z-output)/(t[:, None, None]+1e-5)
        # Match the production JVP path. no_grad activates a fused Transformer
        # inference kernel in this PyTorch version, which lacks forward AD.
        with torch.enable_grad(), torch.backends.cuda.sdp_kernel(enable_flash=False,
                enable_mem_efficient=False, enable_math=True):
            u, derivative = jvp(u_fn, (z, t, r), (v, torch.ones_like(t), torch.zeros_like(r)))
            u, derivative = u.detach(), derivative.detach()
            raw_error = u+(t-r)[:, None, None]*derivative-v
            clipped_error = u+(t-r)[:, None, None]*derivative.clamp(-5, 5)-v
            if index == 0:
                step = 1e-3
                numerical = ((u_fn(z+step*v, t+step, r)-u_fn(z-step*v, t-step, r))/(2*step)).detach()
                fd = dict(step=step,
                    relative_rms=float(torch.sqrt((derivative-numerical).square().mean())/
                                       torch.sqrt(derivative.square().mean()).clamp_min(1e-12)),
                    max_absolute_error=float((derivative-numerical).abs().max()))
            for i in range(8):
                rows.append(dict(t=float(t[i]), r=float(r[i]), endpoint=bool(endpoint[i]),
                    derivative_clip_fraction=float((derivative[i].abs()>5).float().mean()),
                    max_abs_derivative=float(derivative[i].abs().max()),
                    raw_residual_mse=float(raw_error[i].square().mean()),
                    clipped_residual_mse=float(clipped_error[i].square().mean()),
                    target_change_rms=float(torch.sqrt(((t[i]-r[i])*(derivative[i]-derivative[i].clamp(-5, 5))).square().mean()))))
    clipped = [row for row in rows if row['derivative_clip_fraction'] > 0]
    raw = np.asarray([row['raw_residual_mse'] for row in rows])
    def summarize(subset):
        return dict(samples=len(subset),
            clipped_component_fraction=float(np.mean([r['derivative_clip_fraction'] for r in subset])),
            samples_with_clipping=sum(r['derivative_clip_fraction']>0 for r in subset),
            raw_residual_mse=float(np.mean([r['raw_residual_mse'] for r in subset])),
            clipped_residual_mse=float(np.mean([r['clipped_residual_mse'] for r in subset])),
            target_change_rms_median=float(np.median([r['target_change_rms'] for r in subset])))
    return dict(total=summarize(rows), endpoint=summarize([r for r in rows if r['endpoint']]),
        random_intervals=summarize([r for r in rows if not r['endpoint']]),
        top_tenth_sample_share_of_raw_squared_residual=float(np.sort(raw)[-max(1, len(raw)//10):].sum()/raw.sum()),
        finite_difference_check=fd, records=rows)


def time_sampling():
    generator = torch.Generator().manual_seed(20261023)
    a = torch.sigmoid(.8*torch.randn(100000, generator=generator)-.8)
    b = torch.sigmoid(.8*torch.randn(100000, generator=generator)-.8)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    endpoint = torch.rand(100000, generator=generator)<.25
    t, r = torch.where(endpoint, 1., t), torch.where(endpoint, 0., r)
    return dict(samples=len(t), diagonal_fraction=float((t == r).float().mean()),
        deployment_endpoint_fraction=float(((t == 1)&(r == 0)).float().mean()),
        near_diagonal_h_lt_0p01=float(((t-r)<.01).float().mean()),
        random_t_median=float(t[~endpoint].median()), random_r_median=float(r[~endpoint].median()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    batch, tasks = load_fixed_batch()
    checkpoints = dict(
        old_stage1=ROOT/'data/path_meanflow_forest_hab_20261021/stage1_best.pth',
        constrained_stage1=ROOT/'data/path_meanflow_forest_constrained_20261022/stage1_best.pth',
        overfit_single=ROOT/'simulation/diagnostics/forest_stage1_overfit_20261023/single_target_final.pth',
        overfit_eight=ROOT/'simulation/diagnostics/forest_stage1_overfit_20261023/eight_targets_final.pth')
    results = {}
    for name, file in checkpoints.items():
        saved = torch.load(file, map_location='cpu', weights_only=False)
        model = p.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        del saved
        model.eval()
        bn_before = {key: value.clone() for key, value in model.named_buffers()
                     if 'running_' in key or 'num_batches_tracked' in key}
        fixed = take_batch(batch, 1) if name == 'overfit_single' else batch
        original, state = forward_metrics(model, fixed, False)
        batch_norm, batch_state = forward_metrics(model, fixed, True)
        result = dict(running_statistics=original, batch_statistics=batch_norm,
            prediction_coordinate_mse_between_modes=float((state-batch_state).square().mean()))
        # Batch-composition sensitivity of the exact same first task/source.
        first_original, first_eval = forward_metrics(model, take_batch(batch, 1), False)
        first_bn, first_batch = forward_metrics(model, take_batch(batch, 1), True)
        result['first_task_alone'] = dict(running_statistics=first_original, batch_statistics=first_bn)
        if name != 'overfit_single':
            result['first_task_source_matched_composition_effect'] = dict(
                running_statistics_mse=float((state[:8]-first_eval).square().mean()),
                batch_statistics_mse=float((batch_state[:8]-first_batch).square().mean()))
        (args.output_dir/f'{name}_normalization.json').write_text(json.dumps(result, indent=2)+'\n')
        if name != 'overfit_single':
            result['jvp'] = jvp_statistics(model, batch)
        for key, value in model.named_buffers():
            if key in bn_before:
                assert torch.equal(value, bn_before[key]), f'BatchNorm buffer changed: {key}'
        results[name] = result
        print(json.dumps(dict(name=name, **{key: value for key, value in result.items() if key != 'jvp'})), flush=True)
        if 'jvp' in result:
            print(json.dumps(dict(name=name, jvp={key: value for key, value in result['jvp'].items() if key != 'records'})), flush=True)
        del model
        torch.cuda.empty_cache()
    payload = dict(evidence_label='train_only_readonly_mechanism_audit', optimizer_updates=0,
        tasks=tasks, sampling=time_sampling(), results=results,
        sources=dict(paper='https://arxiv.org/abs/2505.13447',
                     official_code='https://github.com/Gsunshine/meanflow/blob/main/meanflow.py'))
    (args.output_dir/'audit.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print(json.dumps(payload['sampling']), flush=True)


if __name__ == '__main__':
    main()
