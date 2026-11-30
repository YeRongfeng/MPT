"""Audit the BN change against old code with an independent backward schedule.

All inputs/weights/RNG are fixed within each comparison. The reference uses
the saved OLD loss and finishes MF backward before endpoint BN can update.
No optimizer is constructed; no parameters or checkpoint files are updated.
"""
import argparse
import ast
import copy
import json
from pathlib import Path

import torch

import posterior_pipeline as pipeline
from simulation.check_meanflow_bn_backward import pair_stats
from simulation.run_forest_stage1_overfit import ROOT, load_fixed_batch


def old_loss_functions():
    file = ROOT/'data/path_meanflow_forest_constrained_20261022/source_snapshot/posterior_pipeline.py'
    module = ast.parse(file.read_text())
    original = next(node for node in module.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'meanflow_transport_loss')
    namespace = dict(pipeline.__dict__)
    exec(compile(ast.Module(body=[copy.deepcopy(original)], type_ignores=[]),
                 str(file), 'exec'), namespace)
    old_delayed = namespace['meanflow_transport_loss']

    reference = copy.deepcopy(original)
    reference.name = 'old_loss_split_backward_reference'
    for index, statement in enumerate(reference.body):
        if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'flow_loss'
                for target in statement.targets):
            reference.body.insert(index+1, ast.Expr(value=ast.Yield(value=ast.Name(
                id='flow_loss', ctx=ast.Load()))))
            break
    else:
        raise AssertionError('Could not locate MF loss in saved old source')

    class DetachCompletedFlow(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id != 'flow_loss':
                return node
            return ast.Call(func=ast.Attribute(value=node, attr='detach', ctx=ast.Load()),
                            args=[], keywords=[])

    result = next(node for node in reference.body if isinstance(node, ast.Return))
    # Complete the endpoint backward later, without traversing the already
    # completed MF graph a second time. Forward values remain unchanged.
    result.value.elts[0] = DetachCompletedFlow().visit(result.value.elts[0])
    reference_module = ast.fix_missing_locations(ast.Module(body=[reference], type_ignores=[]))
    namespace = dict(pipeline.__dict__)
    exec(compile(reference_module, '<old_loss_split_backward_reference>', 'exec'), namespace)
    return old_delayed, namespace[reference.name], ast.unparse(reference_module)


def gradients_for_mode(model, state, batch, source, target, mode, function, seed):
    model.load_state_dict(state, strict=True)
    model.zero_grad(set_to_none=True)
    model.train()
    model.use_gradient_checkpoint = True
    versions = {name: parameter._version for name, parameter in model.named_parameters()}
    before = {name: value.clone() for name, value in model.named_buffers()
              if name.rsplit('.', 1)[-1] in {'running_mean', 'running_var', 'num_batches_tracked'}}
    torch.manual_seed(seed)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    args = (model, batch['map'], batch['start_pose'], batch['goal_pose'],
            source, target, 'cuda')
    kwargs = dict(generator=generator, endpoint_curvature_weight=0.)
    if mode == 'old_split_backward_reference':
        phases = function(*args, **kwargs)
        flow = next(phases)
        flow.backward()
        try:
            next(phases)
        except StopIteration as finished:
            loss, terms = finished.value
        else:
            raise AssertionError('Unexpected extra reference phase')
        loss.backward()
    else:
        loss, terms = function(*args, **kwargs)
        loss.backward()
    assert model.training
    assert all(parameter._version == versions[name] for name, parameter in model.named_parameters())
    after = {name: value.detach().cpu().clone() for name, value in model.named_buffers()
             if name in before}
    bn_updates = {name: int(after[name])-int(before[name]) for name in before
                  if name.endswith('num_batches_tracked')}
    assert len(bn_updates) == 5 and all(delta == 1 for delta in bn_updates.values())
    gradients = [None if value.grad is None else value.grad.detach().cpu().clone()
                 for value in model.parameters()]
    assert all(value is None or torch.isfinite(value).all() for value in gradients)
    result = dict(total_loss=float(loss.detach()), flow_loss=float(terms['flow']),
        endpoint_mse=float(terms['endpoint']), bn_update_counts=bn_updates,
        parameters_updated=False,
        gradient_tensors=sum(value is not None for value in gradients))
    return result, gradients, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=4)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    old_delayed, split_reference, reference_source = old_loss_functions()
    (args.output_dir/'split_reference_source.py').write_text(reference_source+'\n')
    manifest = dict(evidence_label='train_only_zero_update_independent_bn_implementation_audit',
        optimizer_updates=0, tasks=tasks, draws=args.draws,
        fixed_actual_input_tensors=True, uses_validation_or_final=False,
        modes=['old_delayed_backward', 'current_cloned_buffers', 'old_split_backward_reference'],
        reference='saved old source; MF backward before endpoint forward; remaining endpoint backward afterwards',
        gradient_checkpoint=True, dropout=.1, target_fits=0)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    results = {}
    for label, folder in [('previous_best', 'path_meanflow_forest_constrained_20261022'),
                          ('current_best', 'path_meanflow_forest_bn_fixed_20261026')]:
        saved = torch.load(ROOT/'data'/folder/'stage1_best.pth', map_location='cpu', weights_only=False)
        state, model_args = saved['model_state_dict'], saved['model_args']
        del saved
        model = pipeline.PathMeanFlowTransformer(**model_args).to('cuda')
        names = [name for name, _ in model.named_parameters()]
        rows = []
        for draw in range(args.draws):
            seed = 20261023+draw
            source = torch.randn(batch['path_coordinates'].shape, device='cuda',
                generator=torch.Generator(device='cuda').manual_seed(seed+70000))
            values, gradients, buffers = {}, {}, {}
            for mode, function in [('old_delayed_backward', old_delayed),
                                   ('current_cloned_buffers', pipeline.meanflow_transport_loss),
                                   ('old_split_backward_reference', split_reference)]:
                values[mode], gradients[mode], buffers[mode] = gradients_for_mode(
                    model, state, batch, source, batch['path_coordinates'], mode, function, seed)
            reference_values = values['old_split_backward_reference']
            for mode in values:
                for key in ['total_loss', 'flow_loss', 'endpoint_mse']:
                    assert values[mode][key] == reference_values[key], (label, draw, mode, key)
                assert all(torch.equal(value, buffers['old_split_backward_reference'][key])
                           for key, value in buffers[mode].items()), (label, draw, mode)
            comparisons = {mode: pair_stats(value, gradients['old_split_backward_reference'], names)
                for mode, value in gradients.items() if mode != 'old_split_backward_reference'}
            for value, reference in zip(gradients['current_cloned_buffers'],
                                        gradients['old_split_backward_reference']):
                assert (value is None) == (reference is None)
                if value is not None:
                    torch.testing.assert_close(value, reference, rtol=2e-4, atol=1e-6)
            row = dict(draw=draw, seed=seed, values=values,
                       same_bn_buffers_afterwards=True, comparisons_to_split_reference=comparisons)
            rows.append(row)
            print(json.dumps(dict(checkpoint=label, draw=draw,
                map_gradient_relative_difference={mode: comparison['groups']['map_encoder']['relative_difference']
                    for mode, comparison in comparisons.items()})), flush=True)
            del gradients, buffers
        results[label] = rows
        (args.output_dir/(label+'.json')).write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        del model, state
        torch.cuda.empty_cache()
    (args.output_dir/'results.json').write_text(json.dumps(dict(manifest=manifest,
        results=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
