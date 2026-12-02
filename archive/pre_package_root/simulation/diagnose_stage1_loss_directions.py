"""Train-only, zero-update loss-branch gradient and output-geometry diagnosis."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from geometry.constrained_training import fitting_matrices
from simulation.analyze_forest_overfit_curvature import geometry, metric
from simulation.run_forest_stage1_overfit import load_fixed_batch, EVAL_SEED, ROOT, PRIOR
import posterior_pipeline as p


def cpu_grad(loss, params, retain_graph=False):
    gradients = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain_graph)
    return [None if g is None else g.detach().cpu().flatten() for g in gradients]


def scaled_sum(a, b, scale=1.):
    return [(None if x is None and y is None else
             scale*y if x is None else x if y is None else x+scale*y)
            for x, y in zip(a, b)]


def scale_grad(a, scale):
    return [None if g is None else g*scale for g in a]


def alignment(a, b):
    dot = na = nb = 0.
    for x, y in zip(a, b):
        if x is not None:
            na += float(torch.dot(x.double(), x.double()))
        if y is not None:
            nb += float(torch.dot(y.double(), y.double()))
        if x is not None and y is not None:
            dot += float(torch.dot(x.double(), y.double()))
    return dict(first_norm=na**.5, second_norm=nb**.5, dot=dot,
                cosine=dot/max((na*nb)**.5, 1e-30))


def bn_buffers(model):
    return {name: value.clone() for name, value in model.named_buffers()
            if name.rsplit('.', 1)[-1] in {'running_mean', 'running_var', 'num_batches_tracked'}}


def restore_bn(model, saved):
    with torch.no_grad():
        for name, value in model.named_buffers():
            if name in saved:
                value.copy_(saved[name])


def gradient_diagnosis(model, batch, draws):
    params = tuple(model.parameters())
    saved_buffers = bn_buffers(model)
    model.eval()
    start, goal = p.normalize_poses(batch['start_pose'], batch['goal_pose'], model.coordinate_scale, 'cuda')
    # Eight sources per task, in the exact ordering of the previous 64-output
    # probe. Parameter gradients below use source index0 for every task.
    sources = torch.randn(64, 22, 2, device='cuda',
        generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    source = sources.reshape(8, 8, 22, 2)[:, 0]
    one, zero = torch.ones(8, device='cuda'), torch.zeros(8, device='cuda')
    state = model(batch['map'], source, one, zero, start, goal)
    mse = (model.project_zero_sum(state)-batch['path_coordinates']).square().mean()
    peak = model.audit_trajectory_state_curvature(state, start, goal).amax(dim=1)
    # Diagnostic score only: no new term is added to the training objective.
    excess = torch.relu(peak/1.6-1.)
    curvature_score = (excess/(1.+excess)).mean()
    deploy_mse_grad = cpu_grad(mse, params, retain_graph=True)
    deploy_curvature_grad = cpu_grad(curvature_score, params)
    deploy_values = dict(coordinate_mse=float(mse.detach()),
        diagnostic_bounded_peak_excess=float(curvature_score.detach()),
        max_curvatures=peak.detach().cpu().tolist(),
        sources_per_task=1, source_index=0)
    del state, mse, peak, curvature_score
    records = []
    means = {}
    for draw in range(draws):
        restore_bn(model, saved_buffers)
        torch.manual_seed(20261026+draw)
        torch.cuda.manual_seed_all(20261026+draw)
        model.train()
        captured = []

        def capture(module, inputs, output):
            if module.training:
                captured.append((inputs, output))

        hook = model.register_forward_hook(capture)
        try:
            total, terms = p.prior_transport_loss(model, batch, 'cuda',
                generator=torch.Generator(device='cuda').manual_seed(20261026+draw),
                endpoint_curvature_weight=0.)
        finally:
            hook.remove()
        assert len(captured) == 1
        endpoint_args, endpoint_output = captured.pop()
        endpoint = (model.project_zero_sum(endpoint_output)-batch['path_coordinates']).square().mean()
        assert torch.allclose(endpoint.detach(), terms['endpoint'])
        total_grad = cpu_grad(total, params, retain_graph=True)
        endpoint_grad = cpu_grad(.25*endpoint, params)
        flow_grad = scaled_sum(total_grad, endpoint_grad, -1.)
        gradients = dict(total=total_grad, flow=flow_grad, weighted_endpoint=endpoint_grad)
        comparisons = {name: dict(
            vs_deployment_mse=alignment(g, deploy_mse_grad),
            vs_deployment_curvature=alignment(g, deploy_curvature_grad))
            for name, g in gradients.items()}
        comparisons['flow_vs_weighted_endpoint'] = alignment(flow_grad, endpoint_grad)
        values = dict(total=float(total.detach()), flow=float(terms['flow']), endpoint=float(endpoint.detach()))
        # Same source/condition, separately remove dropout and then use running
        # BN statistics. Buffers restored each time, so order cannot change it.
        with torch.no_grad():
            restore_bn(model, saved_buffers)
            model.eval()
            for layer in model.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.train()
            quiet_batch = model(*endpoint_args)
            values['endpoint_no_dropout_batch_bn'] = float(
                (quiet_batch-batch['path_coordinates']).square().mean())
            restore_bn(model, saved_buffers)
            model.eval()
            quiet_running = model(*endpoint_args)
            values['endpoint_no_dropout_running_bn'] = float(
                (quiet_running-batch['path_coordinates']).square().mean())
        for name, gradients_value in gradients.items():
            means[name] = (scale_grad(gradients_value, 1./draws) if name not in means else
                           scaled_sum(means[name], gradients_value, 1./draws))
        records.append(dict(draw=draw, losses=values, gradients=comparisons))
        print(json.dumps(dict(draw=draw, losses=values,
            total_vs_deploy_mse=comparisons['total']['vs_deployment_mse']['cosine'],
            total_vs_deploy_curvature=comparisons['total']['vs_deployment_curvature']['cosine'])), flush=True)
        del total, endpoint, endpoint_output, endpoint_args, quiet_batch, quiet_running
        del gradients, total_grad, endpoint_grad, flow_grad
        torch.cuda.empty_cache()
    restore_bn(model, saved_buffers)
    model.eval()
    assert all(torch.equal(dict(model.named_buffers())[name], value)
               for name, value in saved_buffers.items())
    mean_stats = {name: dict(
        vs_deployment_mse=alignment(g, deploy_mse_grad),
        vs_deployment_curvature=alignment(g, deploy_curvature_grad)) for name, g in means.items()}
    mean_stats['flow_vs_weighted_endpoint'] = alignment(means['flow'], means['weighted_endpoint'])
    return dict(deployment=deploy_values, draws=records, mean_gradients=mean_stats,
        mean_losses={key: float(np.mean([r['losses'][key] for r in records]))
                     for key in records[0]['losses']},
        note='cosine>0 implies local Euclidean descent reduces the diagnostic; not an AdamW update prediction')


@torch.no_grad()
def geometry_diagnosis(model, batch):
    model.eval()
    output = p._direct_cost_forward(model, batch, 'cuda', sources_per_context=8,
        source_generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    start, goal = p.normalize_poses(output['start_pose'], output['goal_pose'], model.coordinate_scale, 'cuda')
    target = batch['path_coordinates'].repeat_interleave(8, dim=0)
    target_geometry = model.evaluate_trajectory_state(target, start, goal)
    controls = output['geometry']['control_points'].double().cpu().numpy()
    truth = target_geometry['control_points'].double().cpu().numpy()
    matrices = fitting_matrices()['audit']
    true_geometry = geometry(truth, matrices)
    records, interventions = [], []
    for alpha in (0., .25, .5, .75, .9, .95, .99, .999, 1.):
        # Oracle output-space interpolation, no parameter changes or repair.
        changed = controls+alpha*(truth-controls)
        geo = geometry(changed, matrices)
        maxima = geo[5].max(axis=1)
        peak_u = geo[5].argmax(axis=1)/10000.
        pass_flags = maxima <= 1.600001
        error = geo[0]-true_geometry[0]
        interventions.append(dict(alpha_toward_true_target=alpha,
            position_rmse_m=float(np.sqrt(np.mean(np.sum(error**2, axis=-1)))),
            max_curvature=metric(maxima), pass_count=int(pass_flags.sum()),
            peaks_within_first_last_tenth=float(((peak_u <= .1) | (peak_u >= .9)).mean())))
        if alpha == 0.:
            for i in range(64):
                records.append(dict(condition=i//8, source_index=i%8,
                    max_curvature=float(maxima[i]), peak_u=float(peak_u[i]),
                    target_max_curvature=float(true_geometry[5][i].max())))
    return dict(candidates=64, audit_points=10001, records=records,
        oracle_interpolations=interventions,
        note='Uses ground truth, not deployable postprocessing or model performance improvement')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    results = {}
    models = dict(full_stage1=PRIOR,
        bn_fixed_after500=ROOT/'simulation/diagnostics/stage1_bn_training_comparison_20261026/fixed_isolated_bn_final.pth')
    for name, file in models.items():
        saved = torch.load(file, map_location='cpu', weights_only=False)
        model = p.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        del saved
        model.use_gradient_checkpoint = True
        print(name, flush=True)
        result = dict(checkpoint=str(file), geometry=geometry_diagnosis(model, batch),
                      gradient=gradient_diagnosis(model, batch, draws=8))
        results[name] = result
        (args.output_dir/f'{name}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        del model
        torch.cuda.empty_cache()
    (args.output_dir/'diagnosis.json').write_text(json.dumps(dict(
        evidence_label='read_only_train_condition_branch_gradient_geometry_diagnostic',
        optimizer_updates=0, tasks=tasks, models=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
