"""Reproduce the frozen validation and separate zero/0.15m stability margins."""
import gc
import json
from pathlib import Path

import torch
from torch.utils.data._utils.collate import default_collate

import posterior_pipeline as pp
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG


@torch.no_grad()
def main():
    root = Path('/home/sdu/MPT')
    run = root/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106'
    output = root/'simulation/diagnostics/stage2_validation_margin_20261107'
    output.mkdir(exist_ok=False)
    method = json.loads((run/'stage2_method.json').read_text())
    indices = method['fixed_validation_indices']
    dataset, _ = pp.make_partial_dataset(
        root/'data/forest_hab_15_9_9p1_yaw_v5_20261104', 'val',
        compute_stability_map=True, compute_stability_if_missing=False,
        mask_seed=20260821, p_mask=1., mask_mode='stage2_independent',
        mask_source='uav', dynamic_mask_noise=False)
    checkpoints = dict(stage1=root/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/stage1_best.pth',
                       stage2=run/'stage2_best.pth')
    summaries = {}
    for name, checkpoint_path in checkpoints.items():
        print('Evaluating', name, flush=True)
        model, _, checkpoint = pp.load_model(checkpoint_path, 'cuda')
        expected = (method['baseline_validation_metrics'] if name == 'stage1'
                    else checkpoint['direct_cost_validation_metrics'])
        del checkpoint
        gc.collect()
        torch.cuda.empty_cache()
        model.eval()
        model.use_gradient_checkpoint = False
        rng = torch.Generator(device='cuda').manual_seed(20350821)
        sources = torch.cat([torch.randn(4*16, model.num_edges, 2, device='cuda', generator=rng)
                             for _ in range(25)])
        records = []
        for offset in range(0, len(indices), 2):
            batch = default_collate([dataset[i] for i in indices[offset:offset+2]])
            result = pp._direct_cost_forward(model, batch, 'cuda', sources_per_context=16,
                source=sources[offset*16:(offset+2)*16])
            geom = result['physical_geometry']
            flags = pp.trajectory_validity_metrics(
                geom['position'], result['cost_map'], MAP_CONFIG.cost_map_info(),
                analytic_yaw=geom['yaw'], analytic_curvature=geom['curvature'],
                analytic_curvature_audit=result['curvature_audit'], mask=result['mask'],
                signed_mask_distance_map=result['signed_mask_distance'],
                mask_trajectory=result['geometry']['position'],
                mask_map_info=pp.CANONICAL_MAP_CONFIG.cost_map_info(),
                start_pose=result['physical_start_pose'], goal_pose=result['physical_goal_pose'],
                condition_ids=result['condition_ids'])
            margin = _sample_cost_map_at_xy_yaw(geom['position'], geom['yaw'], result['cost_map'],
                MAP_CONFIG.cost_map_info(), 'cuda').amin(1)
            hard0 = margin > 0.
            assert torch.equal(flags['stability_ok'], hard0)
            # Remove all mask obstacles from the checker as an independent
            # demonstration that mask dilation never enters stability_ok.
            unmasked = pp.trajectory_validity_metrics(
                geom['position'], result['cost_map'], MAP_CONFIG.cost_map_info(),
                analytic_yaw=geom['yaw'], analytic_curvature=geom['curvature'],
                analytic_curvature_audit=result['curvature_audit'], mask=None,
                start_pose=result['physical_start_pose'], goal_pose=result['physical_goal_pose'],
                condition_ids=result['condition_ids'])
            assert torch.equal(flags['stability_ok'], unmasked['stability_ok'])
            arrays = {k: flags[k].cpu().tolist() for k in
                ['stability_ok', 'finite_ok', 'forbidden_region_ok', 'endpoint_yaw_ok', 'strict_valid']}
            margins = margin.cpu().tolist()
            curvature = result['curvature_audit'].abs().amax(1).cpu().tolist()
            for local, index in enumerate(indices[offset:offset+2]):
                env = dataset.env_list[dataset.indexDict[index][0]]
                for source in range(16):
                    j = local*16+source
                    records.append(dict(index=index, environment=env, source=source,
                        minimum_margin_m=margins[j], hard_margin0=bool(margins[j]>0),
                        hard_margin0p15=bool(margins[j]>.15), max_curvature=curvature[j],
                        **{k: v[j] for k,v in arrays.items()}))
            if len(records) % 320 == 0:
                print(name, len(records), '/1600', flush=True)
        n = len(records)
        count0 = sum(r['hard_margin0'] for r in records)
        count15 = sum(r['hard_margin0p15'] for r in records)
        assert abs(count0/n-expected['stability_ok_rate']) < 1e-12
        assert abs(sum(r['strict_valid'] for r in records)/n-expected['strict_valid_rate']) < 1e-12
        summary = dict(candidates=n, stability_margin0_count=count0, stability_margin0_rate=count0/n,
            stability_margin0p15_count=count15, stability_margin0p15_rate=count15/n,
            original_stability_rate_exactly_reproduced=True,
            checker_equals_uninflated_zero_margin_for_every_candidate=True,
            removing_mask_does_not_change_stability_for_every_candidate=True)
        summaries[name] = summary
        (output/(name+'.json')).write_text(json.dumps(dict(summary=summary, records=records),indent=2)+'\n')
        print(name, summary, flush=True)
        del model, result, flags, unmasked, sources
        gc.collect()
        torch.cuda.empty_cache()
    (output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__ == '__main__':
    main()
