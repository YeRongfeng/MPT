"""Train-only, zero-update probes of input replay and MF endpoint anchoring.

This uses existing admitted targets and does not fit targets, call an optimizer,
or modify any checkpoint. Oracle output offsets are diagnostics, not a method.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jvp

import posterior_pipeline as pipeline
from dataLoader_dit import build_masked_normal_input
from simulation.run_forest_stage1_overfit import ROOT, load_fixed_batch, EVAL_SEED


def noise_replay(batch):
    rows = []
    for index in range(len(batch['map'])):
        image = batch['map'][index].cpu().numpy().transpose(1, 2, 0)
        mask = batch['mask'][index].cpu().numpy()
        images = []
        for _ in range(2):
            np.random.seed(20260821)
            torch.manual_seed(20260821)
            images.append(build_masked_normal_input(image[..., :3], mask, seed=None))
        a, b = images
        seeded_a = build_masked_normal_input(image[..., :3], mask, seed=20260821)
        seeded_b = build_masked_normal_input(image[..., :3], mask, seed=20260821)
        hidden = mask <= .5
        assert np.array_equal(a[..., 3], b[..., 3])
        assert np.array_equal(a[~hidden], b[~hidden])
        assert np.array_equal(seeded_a, seeded_b)
        rows.append(dict(task=index, hidden_fraction=float(hidden.mean()),
            unseeded_input_equal=bool(np.array_equal(a, b)),
            hidden_channel_difference_rms=float(np.sqrt(np.mean(
                (a[hidden, :3]-b[hidden, :3])**2))) if hidden.any() else 0.,
            fixed_seed_input_equal=True))
    return rows


def geometry_error(model, state, target, start, goal):
    a = model.evaluate_trajectory_state(state, start, goal)['position']
    b = model.evaluate_trajectory_state(target, start, goal)['position']
    return float((a-b).square().sum(-1).mean().sqrt())


def probe_model(file, batch, draws):
    saved = torch.load(file, map_location='cpu', weights_only=False)
    model = pipeline.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    metadata = dict(epoch=saved['epoch'], global_update=saved['global_update'])
    del saved
    model.eval()
    model.use_gradient_checkpoint = False
    buffers_before = {k: v.clone() for k, v in model.named_buffers()}
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    start, goal = pipeline.normalize_poses(batch['start_pose'], batch['goal_pose'],
                                         model.coordinate_scale, 'cuda')
    count = len(start)
    target = batch['path_coordinates']
    one, zero = torch.ones(count, device='cuda'), torch.zeros(count, device='cuda')
    generator = torch.Generator(device='cuda').manual_seed(EVAL_SEED)
    records, noise_changes = [], []
    for draw in range(draws):
        source = torch.randn(target.shape, device='cuda', generator=generator)
        with torch.no_grad():
            endpoint = model(batch['map'], source, one, zero, start, goal)
            endpoint_mse = float((endpoint-target).square().mean())
            endpoint_rmse = geometry_error(model, endpoint, target, start, goal)
            offset = target-endpoint
            # Change hidden normal noise only; preserve mask/visible cells/source.
            changed_images = []
            for index in range(count):
                original = batch['map'][index].cpu().numpy().transpose(1, 2, 0)
                mask = batch['mask'][index].cpu().numpy()
                encoded = build_masked_normal_input(original[..., :3], mask,
                    seed=20261027+draw*count+index)
                changed_images.append(torch.from_numpy(encoded.transpose(2, 0, 1).copy()))
            changed_map = torch.stack(changed_images).to('cuda')
            noisy_endpoint = model(changed_map, source, one, zero, start, goal)
            noise_changes.append(dict(draw=draw,
                output_change_position_rmse_m=geometry_error(model, noisy_endpoint,
                    endpoint, start, goal),
                original_position_rmse_m=endpoint_rmse,
                changed_position_rmse_m=geometry_error(model, noisy_endpoint,
                    target, start, goal)))

        t1 = model.sample_timesteps(count, 'cuda', generator)
        t2 = model.sample_timesteps(count, 'cuda', generator)
        cases = [('deployment_interval', one, zero),
                 ('random_off_diagonal', torch.maximum(t1, t2), torch.minimum(t1, t2)),
                 ('diagonal_control', t1, t1)]
        for case, t, r in cases:
            z = (1-t[:, None, None])*target+t[:, None, None]*source
            tangent = source-target

            def velocity(z_arg, t_arg, r_arg):
                prediction = functional_call(model, {**params, **buffers},
                    (batch['map'], z_arg, t_arg, r_arg, start, goal))
                return (z_arg-prediction)/(t_arg[:, None, None]+1e-5)

            with torch.enable_grad(), torch.backends.cuda.sdp_kernel(
                    enable_flash=False, enable_mem_efficient=False, enable_math=True):
                u, du = jvp(velocity, (z, t, r),
                            (tangent, torch.ones_like(t), torch.zeros_like(r)))
            u, du = u.detach(), du.detach()
            dt = (t-r)[:, None, None]
            denominator = t[:, None, None]+1e-5
            if draw == 0:
                def offset_velocity(z_arg, t_arg, r_arg):
                    prediction = functional_call(model, {**params, **buffers},
                        (batch['map'], z_arg, t_arg, r_arg, start, goal)) + offset
                    return (z_arg-prediction)/(t_arg[:, None, None]+1e-5)
                with torch.enable_grad(), torch.backends.cuda.sdp_kernel(
                        enable_flash=False, enable_mem_efficient=False, enable_math=True):
                    actual_u, actual_du = jvp(offset_velocity, (z, t, r),
                        (tangent, torch.ones_like(t), torch.zeros_like(r)))
                torch.testing.assert_close(actual_u.detach(), u-offset/denominator,
                                           rtol=1e-4, atol=2e-5)
                torch.testing.assert_close(actual_du.detach(), du+offset/denominator.square(),
                                           rtol=1e-4, atol=2e-5)
                del actual_u, actual_du
            shifts = []
            for alpha in (0., .5, 1.):
                # A constant oracle offset to f induces these exact changes
                # in u=(z-f)/(t+eps) and its material derivative.
                changed_u = u-alpha*offset/denominator
                changed_du = du+alpha*offset/denominator.square()
                raw = changed_u+dt*changed_du-tangent
                clipped = changed_u+dt*changed_du.clamp(-5, 5)-tangent
                shifts.append(dict(alpha=alpha,
                    endpoint_mse=float(((endpoint+alpha*offset)-target).square().mean()),
                    raw_mf_loss=float(raw.square().mean()),
                    production_mf_loss=float(clipped.square().mean()),
                    raw_residual_difference_rms=float((raw-(u+dt*du-tangent)).square().mean().sqrt()),
                    derivative_clip_fraction=float((changed_du.abs()>5).float().mean())))
            records.append(dict(draw=draw, case=case, t=t.cpu().tolist(), r=r.cpu().tolist(),
                original_endpoint_mse=endpoint_mse, original_endpoint_rmse_m=endpoint_rmse,
                oracle_output_offsets=shifts))
            del u, du, changed_u, changed_du, raw, clipped
        print(json.dumps(dict(checkpoint=str(file), draw=draw+1, draws=draws,
                             endpoint_rmse_m=endpoint_rmse)), flush=True)
    assert all(torch.equal(value, buffers_before[key]) for key, value in model.named_buffers())
    summary = {}
    for case, _, _ in cases:
        selected = [row for row in records if row['case'] == case]
        summary[case] = [dict(alpha=alpha, **{
            key: float(np.mean([row['oracle_output_offsets'][index][key] for row in selected]))
            for key in ('endpoint_mse', 'raw_mf_loss', 'production_mf_loss',
                        'raw_residual_difference_rms', 'derivative_clip_fraction')})
            for index, alpha in enumerate((0., .5, 1.))]
    result = dict(checkpoint=str(file), metadata=metadata, conditions=count,
        source_draws=draws, summary=summary, records=records, noise_changes=noise_changes,
        noise_summary={key: float(np.mean([row[key] for row in noise_changes]))
                       for key in noise_changes[0] if key != 'draw'})
    del model, params, buffers, buffers_before
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    manifest = dict(evidence_label='train_only_readonly_objective_response_not_causal_training_ablation',
        optimizer_updates=0, tasks=tasks, draws=args.draws,
        target_fits=0, source_seed=EVAL_SEED, checkpoints_modified=False,
        production_modified=False,
        oracle_offset='constant_in_z_t_r_per_fixed_condition_and_source; diagnostic_only',
        limitation='Oracle offsets use the target and are not deployable. No full-training causal attribution.')
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    replay = noise_replay(batch)
    (args.output_dir/'input_replay.json').write_text(json.dumps(replay, indent=2)+'\n')
    results = {}
    for name, folder in [('previous', 'path_meanflow_forest_constrained_20261022'),
                         ('bn_fixed', 'path_meanflow_forest_bn_fixed_20261026')]:
        result = probe_model(ROOT/'data'/folder/'stage1_best.pth', batch, args.draws)
        results[name] = result
        (args.output_dir/(name+'.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (args.output_dir/'results.json').write_text(json.dumps(dict(manifest=manifest,
        input_replay=replay, models=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
