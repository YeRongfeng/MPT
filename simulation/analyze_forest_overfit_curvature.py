"""Posthoc geometry/gradient diagnosis of saved overfit checkpoints, no updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from geometry.constrained_training import fitting_matrices
from simulation.run_forest_stage1_overfit import load_fixed_batch, take_batch, EVAL_SEED
import posterior_pipeline as p


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'simulation/diagnostics/forest_stage1_overfit_20261023'


def geometry(controls, matrices):
    basis, first, second = matrices[:3]
    position = np.einsum('nc,bcd->bnd', basis, controls)
    velocity = np.einsum('nc,bcd->bnd', first, controls)
    acceleration = np.einsum('nc,bcd->bnd', second, controls)
    speed = np.linalg.norm(velocity, axis=-1)
    cross = velocity[..., 0]*acceleration[..., 1]-velocity[..., 1]*acceleration[..., 0]
    curvature = np.abs(cross)/np.maximum(speed, 1e-12)**3
    return position, velocity, acceleration, speed, cross, curvature


def metric(values):
    values = np.asarray(values)
    return dict(median=float(np.median(values)), mean=float(np.mean(values)),
                p95=float(np.percentile(values, 95)), maximum=float(values.max()))


def curvature_peak_control_jacobian(controls, matrices, peak):
    first, second = matrices[1][peak], matrices[2][peak]
    v = np.einsum('bc,bcd->bd', first, controls)
    a = np.einsum('bc,bcd->bd', second, controls)
    s = np.linalg.norm(v, axis=-1)
    cross = v[:, 0]*a[:, 1]-v[:, 1]*a[:, 0]
    first, second = first[:, 2:24], second[:, 2:24]
    dx = first*a[:, 1, None]-second*v[:, 1, None]
    dy = second*v[:, 0, None]-first*a[:, 0, None]
    dc = np.stack((dx, dy), axis=-1)
    ds = first[:, :, None]*v[:, None, :]
    return (np.sign(cross)[:, None, None]*dc/s[:, None, None]**3
            -3*np.abs(cross)[:, None, None]*ds/s[:, None, None]**5)


def analyze_controls(predicted, target, conditions, matrices):
    g = geometry(predicted, matrices)
    truth = geometry(target, matrices)
    count, points = g[3].shape
    peak = g[5].argmax(axis=1)
    u = peak/(points-1)
    i = np.arange(count)
    speed_ratio = g[3][i, peak]/truth[3][i, peak]
    normal_acceleration = np.abs(g[4][i, peak])/g[3][i, peak]
    true_normal_acceleration = np.abs(truth[4][i, peak])/truth[3][i, peak]
    normal_ratio = normal_acceleration/np.maximum(true_normal_acceleration, 1e-12)
    # Local analytic derivative wrt physical control coordinates at each peak.
    jac = curvature_peak_control_jacobian(predicted, matrices, peak)
    energy = np.sum(jac**2, axis=-1)
    end_share = energy[:, [0, -1]].sum(axis=1)/np.maximum(energy.sum(axis=1), 1e-20)
    repeats = count//conditions
    grouped = g[0].reshape(conditions, repeats, points, 2)
    grouped_truth = truth[0].reshape(conditions, repeats, points, 2)
    mean_position = grouped.mean(axis=1, keepdims=True)
    total_mse = np.mean(np.sum((grouped-grouped_truth)**2, axis=-1))
    bias_mse = np.mean(np.sum((mean_position-grouped_truth[:, :1])**2, axis=-1))
    variance_mse = np.mean(np.sum((grouped-mean_position)**2, axis=-1))
    np.testing.assert_allclose(total_mse, bias_mse+variance_mse, rtol=1e-9, atol=1e-12)
    mean_controls = predicted.reshape(conditions, repeats, 26, 2).mean(axis=1)
    mean_max_k = geometry(mean_controls, matrices)[5].max(axis=1)
    controls_error = np.linalg.norm(predicted-target, axis=-1)
    interventions = []
    for name, indices in (('replace_C2_C23_with_ground_truth', [2, 23]),
                          ('replace_C2_C3_C22_C23_with_ground_truth', [2, 3, 22, 23])):
        modified = predicted.copy()
        modified[:, indices] = target[:, indices]
        changed = geometry(modified, matrices)
        interventions.append(dict(name=name, oracle_only=True,
            max_curvature=metric(changed[5].max(axis=1)),
            curvature_pass=float((changed[5].max(axis=1) <= 1.600001).mean()),
            position_rmse_to_target_m=float(np.sqrt(np.mean(np.sum((changed[0]-truth[0])**2, axis=-1))))))
    records = [dict(candidate=j, peak_u=float(u[j]), max_curvature=float(g[5][j].max()),
        target_curvature_at_predicted_peak=float(truth[5][j, peak[j]]),
        speed_ratio_at_peak=float(speed_ratio[j]),
        normal_acceleration_ratio_at_peak=float(normal_ratio[j]),
        endpoint_free_control_gradient_energy_share=float(end_share[j])) for j in range(count)]
    return dict(candidates=count, audit_points=points,
        curvature_pass=float((g[5].max(axis=1) <= 1.600001).mean()),
        max_curvature=metric(g[5].max(axis=1)),
        peaks_within_first_last_tenth=float(((u <= .1) | (u >= .9)).mean()),
        peaks_in_first_last_knot_span=float(((u <= 1/23) | (u >= 22/23)).mean()),
        peaks_exact_endpoint=float(((peak == 0) | (peak == points-1)).mean()),
        parameter_fraction_exceeding_limit=metric((g[5] > 1.600001).mean(axis=1)),
        speed_ratio_at_peak=metric(speed_ratio), normal_acceleration_ratio_at_peak=metric(normal_ratio),
        endpoint_free_control_gradient_energy_share=metric(end_share),
        C2_C23_position_error_m=metric(controls_error[:, [2, 23]].flatten()),
        position_rmse_m=float(np.sqrt(total_mse)), bias_rmse_m=float(np.sqrt(bias_mse)),
        source_variation_rmse_m=float(np.sqrt(variance_mse)),
        squared_error_bias_fraction=float(bias_mse/total_mse),
        curvature_of_mean_curve=metric(mean_max_k),
        mean_curve_curvature_pass=float((mean_max_k <= 1.600001).mean()),
        interventions=interventions, records=records)


def parameter_gradient_probe(model, batch):
    """Endpoint MSE versus curvature auxiliary, same eight-source forward graph."""
    model.eval()
    conditions = len(batch['map'])
    if conditions == 1:
        batch = {key: value.repeat_interleave(8, dim=0) for key, value in batch.items()}
    start, goal = p.normalize_poses(batch['start_pose'], batch['goal_pose'], model.coordinate_scale, 'cuda')
    source = torch.randn(8, 22, 2, device='cuda',
        generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    state = model(batch['map'], source, torch.ones(8, device='cuda'),
                  torch.zeros(8, device='cuda'), start, goal)
    reconstruction = (state-batch['path_coordinates']).square().mean()
    curvature, _, _ = p.stage1_endpoint_curvature_auxiliary(model, state, start, goal)
    params = tuple(param for param in model.parameters() if param.requires_grad)
    g1 = torch.autograd.grad(reconstruction, params, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(curvature, params, allow_unused=True)
    n1 = sum(float((g.double()**2).sum()) for g in g1 if g is not None)**.5
    n2 = sum(float((g.double()**2).sum()) for g in g2 if g is not None)**.5
    dot = sum(float((a.double()*b.double()).sum()) for a, b in zip(g1, g2)
              if a is not None and b is not None)
    return dict(batch_size=8, dropout=False, optimizer_updates=0,
        objective='endpoint_reconstruction_MSE_vs_existing_top1percent_curvature_auxiliary',
        reconstruction_loss=float(reconstruction.detach()), curvature_loss=float(curvature.detach()),
        reconstruction_parameter_gradient_norm=n1, curvature_parameter_gradient_norm=n2,
        gradient_norm_ratio=n2/max(n1, 1e-20), cosine=dot/max(n1*n2, 1e-20),
        note='not_the_full_stochastic_MeanFlow_training_gradient_and_not_a_weight_choice')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    batch, tasks = load_fixed_batch()
    matrices = fitting_matrices()['audit']
    results = {}
    for arm, conditions in (('single_target', 1), ('eight_targets', 8)):
        saved = torch.load(SOURCE/f'{arm}_final.pth', map_location='cpu', weights_only=False)
        model = p.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        model.eval()
        del saved
        fixed = take_batch(batch, conditions)
        with torch.no_grad():
            output = p._direct_cost_forward(model, fixed, 'cuda', sources_per_context=64//conditions,
                source_generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
            start, goal = p.normalize_poses(output['start_pose'], output['goal_pose'], model.coordinate_scale, 'cuda')
            target = fixed['path_coordinates'].repeat_interleave(64//conditions, dim=0)
            truth = model.evaluate_trajectory_state(target, start, goal)
            predicted_controls = output['geometry']['control_points'].double().cpu().numpy()
            target_controls = truth['control_points'].double().cpu().numpy()
            result = analyze_controls(predicted_controls, target_controls, conditions, matrices)
            original = json.loads((SOURCE/'summary.json').read_text())['arms'][arm]['final']
            actual_mse = float((output['state']-target).square().mean())
            assert np.isclose(actual_mse, original['coordinate_mse'], rtol=1e-5, atol=1e-8)
        del output, truth
        result['parameter_gradients'] = parameter_gradient_probe(model, fixed)
        results[arm] = result
        print(json.dumps(dict(arm=arm, **{key: value for key, value in result.items() if key != 'records'})), flush=True)
        del model
        torch.cuda.empty_cache()
    (args.output_dir/'analysis.json').write_text(json.dumps(dict(
        evidence_label='posthoc_train_only_geometry_gradient_diagnostic', optimizer_updates=0,
        original_source_checkpoint_dir=str(SOURCE), tasks=tasks, arms=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
