"""Post-hoc fixed-training-condition diagnostic; no optimizer steps or selection."""
import gc
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

import posterior_pipeline as pp


@torch.no_grad()
def main():
    root = Path('/home/sdu/MPT')
    output = root/'simulation/diagnostics/stage2_yaw_stability_20261107'
    dataset, envs = pp.make_partial_dataset(
        root/'data/forest_hab_15_9_9p1_yaw_v5_20261104', 'train',
        compute_stability_map=True, compute_stability_if_missing=False,
        mask_seed=20260821, p_mask=1., mask_mode='stage2_independent',
        mask_source='uav', dynamic_mask_noise=False)
    indices = pp.fixed_validation_indices_per_environment(dataset, envs, count=100, seed=20330821)
    loader = DataLoader(Subset(dataset, indices), batch_size=2, shuffle=False, num_workers=0)
    device = torch.device('cuda')
    assert torch.cuda.is_available()
    checkpoints = dict(
        stage1=root/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/stage1_best.pth',
        stage2=root/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/stage2_best.pth')
    results = dict(evidence_label='posthoc_fixed_train_diagnostic_not_validation_not_final',
        optimizer_steps=0, protected_final_access=False, checkpoint_selection=False,
        conditions=100, sources_per_condition=16, source_seed=20350821,
        tasks=[dict(index=i, environment=dataset.env_list[dataset.indexDict[i][0]],
                    path_id=dataset.indexDict[i][1]) for i in indices],
        mask_variant=0, p_mask=1., context_batch_size=2, metrics={})
    snapshot = None
    for name, path in checkpoints.items():
        print('Evaluating fixed train:', name, flush=True)
        model, _, checkpoint = pp.load_model(path, device)
        del checkpoint
        gc.collect()
        torch.cuda.empty_cache()
        model.eval()
        model.use_gradient_checkpoint = False
        metrics, current = pp.evaluate_direct_cost_stage2(model, loader, device,
            sources_per_context=16, seed=20350821, baseline_snapshot=snapshot,
            return_snapshot=True, sampling_nfe=1)
        if snapshot is None:
            snapshot = current
        results['metrics'][name] = metrics
        print(name, json.dumps(metrics), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (output/'fixed_train_comparison.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
