"""Locate map-conditioning failures using fixed train tasks; zero updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import posterior_pipeline as pipeline
from simulation.run_forest_stage1_overfit import ROOT, EVAL_SEED, load_fixed_batch


def path_difference(model, a, b, start, goal):
    a = model.evaluate_trajectory_state(a, start, goal)['position']
    b = model.evaluate_trajectory_state(b, start, goal)['position']
    return float((a-b).square().sum(-1).mean().sqrt())


def probe(file, batch):
    checkpoint = torch.load(file, map_location='cpu', weights_only=False)
    model = pipeline.PathMeanFlowTransformer(**checkpoint['model_args']).to('cuda')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    metadata = dict(epoch=checkpoint.get('epoch'), global_update=checkpoint.get('global_update'))
    del checkpoint
    model.eval()
    model.use_gradient_checkpoint = False
    count = len(batch['map'])
    source = torch.randn(count, 22, 2, device='cuda',
        generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    start, goal = pipeline.normalize_poses(batch['start_pose'], batch['goal_pose'],
                                         model.coordinate_scale, 'cuda')
    one, zero = torch.ones(count, device='cuda'), torch.zeros(count, device='cuda')
    before = {k: v.clone() for k, v in model.named_buffers()}
    feature_rows, features = [], {}

    def capture(name):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            features[name] = value.detach()
        return hook

    handles = [model.map_fe_block4.register_forward_hook(capture('cnn')),
               model.guidance_encoder.map_attn.register_forward_hook(capture('map_attention')),
               model.guidance_encoder.register_forward_hook(capture('guidance'))]
    def capture_guidance_residual(module, inputs, output):
        features['guidance_before_self_attention'] = inputs[0].detach()
        features['guidance_raw_queries'] = inputs[0].detach()-features['map_attention']
        features['guidance_after_self_attention'] = output.detach()
    handles.append(model.guidance_encoder.guidance_self_layers[0].register_forward_hook(
        capture_guidance_residual))
    for index, block in enumerate(model.dit_blocks):
        handles.append(block.register_forward_hook(capture(f'path_block_{index}')))
    with torch.no_grad():
        original = model(batch['map'], source, one, zero, start, goal)
        original_features = {k: v.clone() for k, v in features.items()}
        inputs = dict(original=batch['map'])
        flat = batch['map'].clone()
        normals = torch.zeros_like(flat[:, :3])
        normals[:, 2] = 1.
        flat[:, :3] = torch.where(batch['mask'][:, None]>.5, normals, flat[:, :3])
        inputs['flat_visible_normals_same_mask'] = flat
        inputs['real_other_task_map'] = batch['map'].roll(1, 0)
        # The two maps below retain the exact same visibility and hidden noise.
        swapped = batch['map'].clone()
        swapped[:, :3] = torch.where(batch['mask'][:, None]>.5,
            batch['map'].roll(1, 0)[:, :3], swapped[:, :3])
        inputs['other_task_normals_same_mask'] = swapped
        masks = batch['mask'][:, None]
        for name, value in inputs.items():
            changed = model(value, source, one, zero, start, goal)
            feature_rows.append(dict(intervention=name,
                input_rms_change=float((value-batch['map']).square().mean().sqrt()),
                position_change_rmse_m=path_difference(model, changed, original, start, goal),
                position_error_rmse_m=path_difference(model, changed, batch['path_coordinates'], start, goal),
                coordinate_mse=float((changed-batch['path_coordinates']).square().mean()),
                feature_change={k: dict(rms=float((v-original_features[k]).square().mean().sqrt()),
                    original_rms=float(original_features[k].square().mean().sqrt()))
                    for k, v in features.items()}))
        for handle in handles:
            handle.remove()
        # Remove only terrain-derived attention output; preserve task/time query.
        def without_map(module, args, output):
            return torch.zeros_like(output[0]), output[1]
        hook = model.guidance_encoder.map_attn.register_forward_hook(without_map)
        try:
            no_map = model(batch['map'], source, one, zero, start, goal)
        finally:
            hook.remove()
        feature_rows.append(dict(intervention='remove_map_attention_output_keep_task_time_queries',
            position_change_rmse_m=path_difference(model, no_map, original, start, goal),
            position_error_rmse_m=path_difference(model, no_map, batch['path_coordinates'], start, goal)))

        # Separate a learned map bottleneck from incorrect running statistics.
        bn_layers = [layer for layer in model.modules()
                     if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)]
        for layer in bn_layers:
            layer.train()
            layer.track_running_stats = False
        try:
            batch_bn = model(batch['map'], source, one, zero, start, goal)
            batch_bn_swapped = model(inputs['real_other_task_map'], source, one, zero, start, goal)
            bn_control = dict(
                original_error_rmse_m=path_difference(model, batch_bn, batch['path_coordinates'], start, goal),
                map_swap_change_rmse_m=path_difference(model, batch_bn_swapped, batch_bn, start, goal),
                running_vs_batch_output_rmse_m=path_difference(model, batch_bn, original, start, goal))
            # Hold each dropout mask fixed across original/swapped maps. This
            # distinguishes noise in two forwards from actual map sensitivity.
            model.train()
            dropout_control = []
            for draw in range(8):
                torch.manual_seed(20261027+draw)
                noisy_original = model(batch['map'], source, one, zero, start, goal)
                torch.manual_seed(20261027+draw)
                noisy_swapped = model(inputs['real_other_task_map'], source, one, zero, start, goal)
                dropout_control.append(dict(draw=draw,
                    original_error_rmse_m=path_difference(model, noisy_original,
                        batch['path_coordinates'], start, goal),
                    map_swap_change_rmse_m=path_difference(model, noisy_swapped,
                        noisy_original, start, goal)))
            stochastic_settings = []
            for layer in model.modules():
                if isinstance(layer, torch.nn.Dropout):
                    stochastic_settings.append((layer, 'p', layer.p))
                    layer.p = 0.
                elif isinstance(layer, torch.nn.MultiheadAttention):
                    stochastic_settings.append((layer, 'dropout', layer.dropout))
                    layer.dropout = 0.
            try:
                quiet_original = model(batch['map'], source, one, zero, start, goal)
                quiet_swapped = model(inputs['real_other_task_map'], source, one, zero, start, goal)
                quiet_train_control = dict(
                    original_error_rmse_m=path_difference(model, quiet_original,
                        batch['path_coordinates'], start, goal),
                    map_swap_change_rmse_m=path_difference(model, quiet_swapped,
                        quiet_original, start, goal),
                    difference_from_eval_batch_bn_rmse_m=path_difference(model,
                        quiet_original, batch_bn, start, goal))
            finally:
                for layer, attr, value in stochastic_settings:
                    setattr(layer, attr, value)
        finally:
            model.eval()
            for layer in bn_layers:
                layer.eval()
                layer.track_running_stats = True

    # Determine where sensitivity is lost, using the actual endpoint error.
    image = batch['map'].detach().clone().requires_grad_(True)
    parameters = list(model.named_parameters())
    state = model(image, source, one, zero, start, goal)
    loss = (state-batch['path_coordinates']).square().mean()
    gradient = torch.autograd.grad(loss, [image]+[v for _, v in parameters], allow_unused=True)
    input_gradient = gradient[0]
    groups = {}
    for (name, _), value in zip(parameters, gradient[1:]):
        group = ('map_encoder' if name.startswith('map_fe_block') else
                 'guidance_encoder' if name.startswith('guidance_encoder') else
                 'other')
        group_row = groups.setdefault(group, dict(squared_norm=0., tensors=0, nonzero=0))
        group_row['tensors'] += 1
        if value is not None:
            group_row['squared_norm'] += float(value.double().square().sum())
            group_row['nonzero'] += int(bool(value.abs().max()>0))
    for row in groups.values():
        row['norm'] = row.pop('squared_norm')**.5
    result = dict(checkpoint=str(file), metadata=metadata,
        conditions=count, sources_per_condition=1, interventions=feature_rows,
        endpoint_coordinate_mse=float(loss.detach()), endpoint_parameter_gradient_groups=groups,
        batch_bn_no_dropout_control=bn_control,
        batch_bn_dropout_enabled_same_mask_control=dropout_control,
        batch_bn_training_mode_without_dropout_control=quiet_train_control,
        endpoint_input_gradient_norm=float(input_gradient.double().square().sum().sqrt()),
        terrain_input_gradient_norm=float(input_gradient[:, :3].double().square().sum().sqrt()),
        mask_input_gradient_norm=float(input_gradient[:, 3].double().square().sum().sqrt()))
    assert all(torch.equal(value, before[key]) for key, value in model.named_buffers())
    del model, parameters, gradient, state, loss, features, original_features, before
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    manifest = dict(evidence_label='train_only_readonly_map_dependency_diagnostic',
        tasks=tasks, optimizer_updates=0, target_fits=0, seed=EVAL_SEED,
        uses_validation_or_final=False, candidates_per_model=8,
        note='Input and feature interventions are diagnostics, not replacement planner results.')
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    results = {}
    for name, file in [
        ('raw_fit_best', 'path_meanflow_forest_hab_20261021/stage1_best.pth'),
        ('previous_best', 'path_meanflow_forest_constrained_20261022/stage1_best.pth'),
        ('previous_last', 'path_meanflow_forest_constrained_20261022/stage1_last.pth'),
        ('bn_fixed_best', 'path_meanflow_forest_bn_fixed_20261026/stage1_best.pth'),
        ('bn_fixed_last', 'path_meanflow_forest_bn_fixed_20261026/stage1_last.pth')]:
        result = probe(ROOT/'data'/file, batch)
        results[name] = result
        (args.output_dir/(name+'.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(model=name,
            interventions=[{k: v for k, v in row.items() if k!='feature_change'}
                           for row in result['interventions']],
            gradients=result['endpoint_parameter_gradient_groups'])), flush=True)
    (args.output_dir/'results.json').write_text(json.dumps(dict(manifest=manifest,
        models=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
