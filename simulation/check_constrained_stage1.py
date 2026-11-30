"""Real forest lazy-target preflight. No optimizer updates; GPU on request."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from geometry.constrained_training import RejectedTarget, collate_admitted_targets
from posterior_pipeline import make_partial_dataset, default_model_args, prior_transport_loss
from dit.Models import PathMeanFlowTransformer


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20260821)
    envs = [f'env{i:06d}' for i in (0, 7, 12, 25, 44, 73, 86, 94)]
    dataset, _ = make_partial_dataset(str(ROOT/'data/forest'), 'train', mask_source='uav',
        mask_seed=20260821, p_mask=.5, dynamic_mask_noise=False,
        environment_names=envs, constrained_target_cache=args.output_dir/'target_cache/train')
    indices = [i for i, (_, p) in enumerate(dataset.indexDict) if p in (0, 1)]
    rows, accepted, reasons = [], [], Counter()
    for i in indices:
        item = dataset[i]
        rejected = isinstance(item, RejectedTarget)
        row = dict(index=i, environment=envs[dataset.indexDict[i][0]],
            path=dataset.indexDict[i][1], rejected=rejected)
        if rejected:
            row['reasons'] = item.reasons
            reasons.update(item.reasons)
        else:
            accepted.append(item)
            rep = dataset._path_representation
            dense = item['dense_target_trajectory'].numpy()
            assert dense.shape == (1001, 2)
            assert float(rep.audit_curvature(item['path_coordinates'], item['start_pose'], item['goal_pose']).max()) <= 1.600001
            assert torch.isfinite(item['path_coordinates']).all()
            row['max_curvature'] = float(item['trajectory_state_fit_max_curvature'])
        rows.append(row)
        print(json.dumps(row), flush=True)
    fits = dataset._constrained_target_cache.fits
    # A second access must reuse both admitted and rejected fit records.
    for i, row in zip(indices, rows):
        again = dataset[i]
        assert isinstance(again, RejectedTarget) == row['rejected']
    assert dataset._constrained_target_cache.fits == fits
    # Separate dataset/process can reuse files rather than worker-local memory.
    second, _ = make_partial_dataset(str(ROOT/'data/forest'), 'train', mask_source='uav',
        mask_seed=20260821, p_mask=.5, dynamic_mask_noise=False,
        environment_names=envs, constrained_target_cache=args.output_dir/'target_cache/train')
    worker_batches = list(DataLoader(Subset(second, indices), batch_size=8, num_workers=2,
        multiprocessing_context='spawn', collate_fn=collate_admitted_targets))
    assert sum(b['_target_admission']['attempted'] for b in worker_batches) == len(indices)
    assert sum(b['_target_admission']['used'] for b in worker_batches) == len(accepted)
    assert len(accepted) >= 8, f'Only {len(accepted)} admitted samples in preflight'
    result = dict(samples=len(rows), admitted=len(accepted), rejected=len(rows)-len(accepted),
        rejection_reasons=dict(reasons), cache_reused=True, multiworker_collation=True,
        rows=rows, optimizer_updates=0)
    if args.device == 'cuda':
        assert torch.cuda.is_available(), 'Requested GPU preflight; cannot silently use CPU'
        batch = collate_admitted_targets(accepted[:8])
        model = PathMeanFlowTransformer(**default_model_args()).to('cuda')
        model.train()
        torch.cuda.reset_peak_memory_stats()
        loss, terms = prior_transport_loss(model, batch, 'cuda', endpoint_curvature_weight=0.)
        assert torch.isfinite(loss), 'Non-finite forward loss'
        assert int(terms['invalid_demo_curvature']) == 0, terms
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        result.update(gpu=torch.cuda.get_device_name(0), batch_size=8, loss=float(loss.detach()),
            invalid_demo_curvature=int(terms['invalid_demo_curvature']),
            finite_gradient_tensors=len(gradients), peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
    (args.output_dir/f'preflight_{args.device}.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
