"""Zero-update check of initial map gates and trained routing strengths."""
import argparse
import json
from pathlib import Path

import torch

import posterior_pipeline as pipeline
from simulation.run_forest_stage1_overfit import ROOT, EVAL_SEED, load_fixed_batch
from simulation.diagnose_stage1_map_dependency import path_difference


def inspect_model(model, batch, source):
    model.eval()
    model.use_gradient_checkpoint = False
    start, goal = pipeline.normalize_poses(batch['start_pose'], batch['goal_pose'],
                                         model.coordinate_scale, 'cuda')
    count = len(start)
    one, zero = torch.ones(count, device='cuda'), torch.zeros(count, device='cuda')
    rows, handles = [], []
    for index, block in enumerate(model.dit_blocks):
        def capture(module, inputs, output, block_index=index):
            fields = output.chunk(9, dim=-1)
            rows.append(dict(block=block_index,
                self_attention_gate_rms=float(fields[2].square().mean().sqrt()),
                cross_attention_gate_rms=float(fields[5].square().mean().sqrt()),
                ffn_gate_rms=float(fields[8].square().mean().sqrt())))
        handles.append(block.adaLN_modulation.register_forward_hook(capture))
    with torch.no_grad():
        state = model(batch['map'], source, one, zero, start, goal)
    for hook in handles:
        hook.remove()
    with torch.no_grad():
        swapped_map = model(batch['map'].roll(1, 0), source, one, zero, start, goal)
        swapped_source = model(batch['map'], source.roll(1, 0), one, zero, start, goal)
        swapped_pose = model(batch['map'], source, one, zero, start.roll(1, 0), goal.roll(1, 0))
        result = dict(gates=rows,
            map_swap_change_m=path_difference(model, swapped_map, state, start, goal),
            source_swap_change_m=path_difference(model, swapped_source, state, start, goal),
            pose_input_swap_change_fixed_decoder_m=path_difference(model, swapped_pose, state, start, goal),
            position_error_rmse_m=path_difference(model, state, batch['path_coordinates'], start, goal))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    source = torch.randn(8, 22, 2, device='cuda',
        generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    model_args = pipeline.default_model_args()
    torch.manual_seed(20260821)
    initial = pipeline.PathMeanFlowTransformer(**model_args).to('cuda')
    result = inspect_model(initial, batch, source)
    assert result['map_swap_change_m'] == 0.
    assert all(row['cross_attention_gate_rms'] == 0. for row in result['gates'])
    initial.train()
    initial.use_gradient_checkpoint = True
    loss, _ = pipeline.prior_transport_loss(initial, batch, 'cuda',
        generator=torch.Generator(device='cuda').manual_seed(20261027))
    gradients = torch.autograd.grad(loss, tuple(initial.parameters()), allow_unused=True)
    groups = {}
    for (name, _), gradient in zip(initial.named_parameters(), gradients):
        group = ('map_encoder' if name.startswith('map_fe_block') else
                 'guidance' if name.startswith('guidance_encoder') else 'other')
        groups[group] = groups.get(group, 0.) + (
            float(gradient.double().square().sum()) if gradient is not None else 0.)
    result['first_backward_gradient_norms'] = {k: v**.5 for k, v in groups.items()}
    assert groups['map_encoder'] == groups['guidance'] == 0.
    results = dict(reconstructed_random_initialization=result)
    del initial, loss, gradients
    torch.cuda.empty_cache()
    for name, file in [
        ('previous_full_best', 'data/path_meanflow_forest_constrained_20261022/stage1_best.pth'),
        ('current_full_best', 'data/path_meanflow_forest_bn_fixed_20261026/stage1_best.pth'),
        ('current_full_last', 'data/path_meanflow_forest_bn_fixed_20261026/stage1_last.pth'),
        ('paired_warm_start_fixed500', 'simulation/diagnostics/stage1_bn_training_comparison_20261026/fixed_isolated_bn_final.pth')]:
        checkpoint = torch.load(ROOT/file, map_location='cpu', weights_only=False)
        model = pipeline.PathMeanFlowTransformer(**checkpoint['model_args']).to('cuda')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        results[name] = inspect_model(model, batch, source)
        print(name, json.dumps(results[name]), flush=True)
        del model
        torch.cuda.empty_cache()
    payload = dict(evidence_label='train_only_initialization_and_endpoint_routing_diagnostic',
        optimizer_updates=0, tasks=tasks, source_seed=EVAL_SEED,
        initial_model='reconstructed_from_current_architecture_and_seed; not an archived step0 checkpoint',
        pose_intervention='only network pose inputs changed; geometry decoder poses held fixed',
        limitation='Only best and last are archived. No claim about map-response evolution at intermediate epochs.',
        results=results)
    (args.output_dir/'results.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print('initialization', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
