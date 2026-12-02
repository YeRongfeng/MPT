"""Cross-evaluate epoch4/5 Stage-1 validation losses with matched RNG seeds."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

import posterior_pipeline as pipeline
from geometry.constrained_training import collate_admitted_targets

ROOT = Path(__file__).resolve().parents[1]


def checkpoint_loss(saved):
    components = saved['val_loss_components']
    return dict(total=saved['val_loss'], flow=components['flow'],
                endpoint=components['endpoint'], origin='original_validation_record')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    run = ROOT/'data/path_meanflow_forest_map_warmstart_20261027'
    configuration = json.loads((run/'run_manifest.json').read_text())
    # The loss function has not changed since the actual training run.
    assert (run/'source_snapshot/posterior_pipeline.py').read_bytes() == (ROOT/'posterior_pipeline.py').read_bytes()
    source = torch.load(run/'stage1_epoch_004.pth', map_location='cpu', weights_only=False)
    dataset, _ = pipeline.make_partial_dataset(str(ROOT/configuration['data']), 'val',
        mask_seed=configuration['mask_seed'], p_mask=configuration['p_mask'],
        mask_mode='stage1_demo_valid', mask_source=configuration['mask_source'],
        vehicle_radius_meters=source['vehicle_radius_meters'], dynamic_mask_noise=False,
        environment_names=source['stage1_environment_split']['validation'],
        constrained_target_cache=run/'target_cache/val')
    expected_admitted = source['target_admission']['validation']['used']
    source_loss = checkpoint_loss(source)
    del source
    batches = []
    attempted = admitted = 0
    # Freeze the actual input tensors, labels, rejected positions and batch sizes.
    # Loading on CPU with fitting disabled also prevents any target-cache writes.
    with patch('geometry.constrained_training.fit_constrained_path',
               new=lambda *a, **k: (_ for _ in ()).throw(AssertionError('Unexpected target fitting'))):
        for begin in range(0, len(dataset), configuration['batch_size']):
            items = [dataset[index] for index in range(begin, min(begin+configuration['batch_size'], len(dataset)))]
            batch = collate_admitted_targets(items)
            attempted += batch['_target_admission']['attempted']
            admitted += batch['_target_admission']['used']
            if batch['_target_admission']['used']:
                batches.append(batch)
            if attempted % 200 == 0:
                print(f'Frozen validation inputs: {attempted}/{len(dataset)}; admitted={admitted}', flush=True)
    assert admitted == expected_admitted == 924 and attempted == 1000
    assert dataset._constrained_target_cache.fits == 0
    seed4, seed5 = configuration['seed']+3, configuration['seed']+4
    matrix = {str(seed4): {'epoch4': source_loss}, str(seed5): {}}
    for epoch, seed in [(5, seed4), (4, seed5)]:
        saved = torch.load(run/f'stage1_epoch_{epoch:03d}.pth', map_location='cpu', weights_only=False)
        if epoch == 5:
            matrix[str(seed5)]['epoch5'] = checkpoint_loss(saved)
        model = pipeline.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        del saved
        model.eval()
        model.use_gradient_checkpoint = False
        versions = {name: value._version for name, value in model.named_parameters()}
        bn_before = {name: value.clone() for name, value in model.named_buffers()
                     if name.rsplit('.', 1)[-1] in {'running_mean','running_var','num_batches_tracked'}}
        generator = torch.Generator(device='cuda').manual_seed(seed)
        totals = dict(total=0., flow=0., endpoint=0.)
        count = 0
        for index, batch in enumerate(batches):
            with torch.enable_grad():
                loss, terms = pipeline.prior_transport_loss(model, batch, 'cuda', generator=generator,
                    endpoint_curvature_weight=0., endpoint_curvature_tail_ratio=.01)
            used = terms['used_examples']
            count += used
            totals['total'] += float(loss.detach())*used
            totals['flow'] += float(terms['flow'])*used
            totals['endpoint'] += float(terms['endpoint'])*used
            del loss, terms
            if (index+1) % 25 == 0:
                print(f'epoch={epoch} fixed_seed={seed}: {index+1}/{len(batches)} batches', flush=True)
        assert count == admitted
        assert all(value._version == versions[name] and value.grad is None
                   for name, value in model.named_parameters())
        assert all(torch.equal(dict(model.named_buffers())[name], value) for name,value in bn_before.items())
        result = {key: value/count for key,value in totals.items()}
        result.update(origin='new_cross_seed_evaluation', admitted=count)
        matrix[str(seed)][f'epoch{epoch}'] = result
        print(json.dumps(dict(epoch=epoch, seed=seed, **result)), flush=True)
        (args.output_dir/'matrix_partial.json').write_text(json.dumps(matrix, indent=2)+'\n')
        del model, bn_before
        torch.cuda.empty_cache()
    payload = dict(evidence_label='paired_seed_cross_evaluation_of_original_stage1_validation_loss',
        optimizer_updates=0, input_candidates=attempted, admitted=admitted,
        original_batch_size=configuration['batch_size'], batches=len(batches),
        frozen_actual_input_tensors=True, target_fits=0, validation_mode='eval_with_grad_enabled_for_JVP',
        endpoint_curvature_weight=0., objective='MF + 0.25 endpoint MSE',
        diagonal_cells='original checkpoint validation records with their original seed',
        off_diagonal_cells='new full-validation evaluation of the other checkpoint with exactly that seed',
        loss_source_identical_to_training_snapshot=True, matrix=matrix)
    (args.output_dir/'results.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
