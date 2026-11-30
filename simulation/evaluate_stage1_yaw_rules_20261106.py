"""Paired best Stage1 checkpoints, crossed with old/new yaw fields; validation only."""
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

import dataLoader_dit as dl
import posterior_pipeline as pp
from grad_optimizer import _sample_cost_map_at_xy_yaw, trajectory_validity_metrics
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG
from simulation.offline_pass_rates import summarize_pass_rates, curvature_pass

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'simulation/diagnostics/forest_hab_15_9_9p1_offline_20261102'
OUTPUT = ROOT / 'simulation/diagnostics/stage1_best_cross_yaw_20261106'


def summarize(records):
    result = summarize_pass_rates(records)
    found = np.array([r['found'] for r in records], bool)
    result['conditional_on_found'] = {
        k.replace('_count', '_rate'): v / max(int(found.sum()), 1)
        for k, v in result.items() if k.endswith('_count') or '_count_' in k
        if not k.startswith('safe_at_') and k not in ('found_count', 'trajectory_count')
    }
    margin = np.array([r['stability_margin_min_m'] for r in records])
    margin_ok = found & (margin >= .15 - SAFETY_COST_CONFIG.hard_constraint_epsilon)
    result['stability_margin_0p15_count'] = int(margin_ok.sum())
    result['stability_margin_0p15_rate'] = float(margin_ok.mean())
    other = np.array([r['finite_ok'] and r['forbidden_region_ok'] and r['endpoint_yaw_ok'] for r in records])
    for cap, suffix in [(1.6, '1p6'), (2.1, '2p1')]:
        flags = margin_ok & other & curvature_pass([r['max_curvature'] for r in records], cap)
        result['joint_margin_0p15_rate_' + suffix] = float(flags.mean())
    return result


@torch.no_grad()
def evaluate_comparison(checkpoints, output_dir, reference_records):
    output_dir.mkdir(exist_ok=False)
    manifest = json.loads((REFERENCE / 'manifest.json').read_text())
    tasks = manifest['tasks']
    dataset, _ = pp.make_partial_dataset(
        manifest['dataset_root'], manifest['split'], compute_stability_map=False,
        mask_seed=manifest['mask_seed'], p_mask=manifest['p_mask'],
        mask_mode=manifest['mask_mode'], mask_source=manifest['mask_source'],
        dynamic_mask_noise=False)
    plan = dict(manifest, checkpoints={k: str(v) for k, v in checkpoints.items()},
        evidence_label='paired_validation_crossed_yaw_rules_not_final',
        rules=['old_frozen_stability_map', 'new_yaw_v5'], task_selection='existing_frozen_validation_tasks',
        physical_paths_generated_once_per_model=True, new_training_started=False,
        context_batch_size=2, reference_manifest=str(REFERENCE / 'manifest.json'))
    (output_dir / 'manifest.json').write_text(json.dumps(plan, indent=2) + '\n')
    fields = {}
    for n, task in enumerate(tasks):
        env = task['environment']
        assert dataset.env_list[dataset.indexDict[task['index']][0]] == env
        assert dataset.indexDict[task['index']][1] == task['path_id']
        static = dataset._get_env_static_data(env)
        path = Path(manifest['dataset_root']) / manifest['split'] / env / 'stability_map.npz'
        with np.load(path) as saved:
            old = torch.from_numpy(saved['cost_map'].astype(np.float32))
        labels = dl.compute_map_yaw_bins(static['normal_x'], static['normal_y'], static['normal_z'], yaw_bins=36)
        new = torch.as_tensor(dl.generate_sdf_from_yaw_stability(labels,
            voxel_size_xy=MAP_CONFIG.resolution, yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight)).float()
        fields[env] = {'old': old, 'new': new}
        if (n + 1) % 20 == 0:
            print('prepared yaw fields', n + 1, '/', len(tasks), flush=True)
    device = torch.device('cuda')
    assert torch.cuda.is_available()
    summaries = {}
    for name, checkpoint_path in checkpoints.items():
        started = time.monotonic()
        model, _, checkpoint = pp.load_model(checkpoint_path, device)
        checkpoint_info = dict(epoch=checkpoint.get('stage2_epoch', checkpoint.get('epoch')),
            global_update=checkpoint.get('stage2_global_update', checkpoint.get('global_update')))
        for key in ('stability_h_meters', 'stability_a_meters', 'stability_b_meters', 'curvature_limit'):
            assert checkpoint['safety_cost_config'][key] == getattr(SAFETY_COST_CONFIG, key)
        del checkpoint
        gc.collect()
        torch.cuda.empty_cache()
        model.eval()
        model.use_gradient_checkpoint = False
        generator = torch.Generator(device=device).manual_seed(manifest['source_seed'])
        sources = torch.cat([torch.randn(min(4, len(tasks)-i)*16, model.num_edges, 2,
            device=device, generator=generator) for i in range(0, len(tasks), 4)])
        records = {'old': [], 'new': []}
        positions, yaws = [], []
        first_batch = None
        for offset in range(0, len(tasks), 2):
            task_batch = tasks[offset:offset+2]
            batch = default_collate([dataset[t['index']] for t in task_batch])
            batch['cost_map'] = torch.stack([fields[t['environment']]['old'] for t in task_batch])
            if first_batch is None:
                first_batch = batch
            out = pp._direct_cost_forward(model, batch, device, sources_per_context=16,
                source=sources[offset*16:(offset+len(task_batch))*16], sampling_nfe=1)
            geom = out['physical_geometry']
            found = (torch.isfinite(geom['position']).flatten(1).all(1)
                & torch.isfinite(out['state']).flatten(1).all(1)
                & (torch.linalg.vector_norm(geom['position'][:,1:]-geom['position'][:,:-1], dim=-1).sum(1)>1e-6))
            positions.append(geom['position'].cpu().numpy())
            yaws.append(geom['yaw'].cpu().numpy())
            for rule in ('old', 'new'):
                cost = torch.stack([fields[t['environment']][rule] for t in task_batch]).to(device).repeat_interleave(16, 0)
                validity = trajectory_validity_metrics(geom['position'], cost, MAP_CONFIG.cost_map_info(),
                    analytic_yaw=geom['yaw'], analytic_curvature=geom['curvature'],
                    analytic_curvature_audit=out['curvature_audit'], mask=out['mask'],
                    signed_mask_distance_map=out['signed_mask_distance'],
                    mask_trajectory=out['geometry']['position'], mask_map_info=pp.CANONICAL_MAP_CONFIG.cost_map_info(),
                    start_pose=out['physical_start_pose'], goal_pose=out['physical_goal_pose'],
                    condition_ids=out['condition_ids'])
                margins = _sample_cost_map_at_xy_yaw(geom['position'], geom['yaw'], cost,
                    MAP_CONFIG.cost_map_info(), device).amin(1).cpu().tolist()
                flags = {k: validity[k].cpu().tolist() for k in
                    ('finite_ok', 'endpoint_yaw_ok', 'forbidden_region_ok', 'stability_ok', 'curvature_ok', 'strict_valid')}
                maxima = out['curvature_audit'].abs().amax(1).cpu().tolist()
                for i, task in enumerate(task_batch):
                    for s in range(16):
                        j = i*16+s
                        records[rule].append(dict(**task, source_index=s, found=bool(found[j]),
                            max_curvature=maxima[j], stability_margin_min_m=margins[j],
                            **{k: v[j] for k, v in flags.items()}))
            if (offset+len(task_batch)) % 20 == 0:
                print(name, (offset+len(task_batch))*16, '/1600', flush=True)
        if name == 'old_best':
            original = json.loads((REFERENCE / reference_records).read_text())['records']
            for actual, expected in zip(records['old'], original):
                for k in ('environment', 'path_id', 'source_index', 'found', 'finite_ok', 'endpoint_yaw_ok',
                          'forbidden_region_ok', 'stability_ok', 'curvature_ok', 'strict_valid'):
                    assert actual[k] == expected[k], (k, actual, expected)
            assert len(original) == len(records['old']) == 1600
            print('Old-best / old-rule flags exactly reproduce frozen 1600-candidate evaluation', flush=True)
        all_positions = np.concatenate(positions)
        np.savez_compressed(output_dir / (name + '_paths.npz'), position=all_positions, yaw=np.concatenate(yaws))
        from simulation.evaluate_forest_stage1_comparison import latency
        timing = latency(model, first_batch, device)
        lengths = np.linalg.norm(np.diff(all_positions, axis=1), axis=2).sum(axis=1)
        for rule in ('old', 'new'):
            summary = summarize(records[rule])
            summary['checkpoint'] = checkpoint_info
            summary['planning_latency'] = timing
            summary['path_length_median_m'] = float(np.median(lengths))
            summary['max_curvature_median'] = float(np.median([r['max_curvature'] for r in records[rule]]))
            summaries[name + '__' + rule] = summary
            (output_dir / (name + '__' + rule + '.json')).write_text(json.dumps(dict(summary=summary, records=records[rule]), indent=2)+'\n')
            print(name, rule, json.dumps(summary), flush=True)
        print(name, 'seconds', time.monotonic()-started, flush=True)
        del model, out, cost, sources
        gc.collect()
        torch.cuda.empty_cache()
    (output_dir / 'summary.json').write_text(json.dumps(summaries, indent=2)+'\n')
    print('COMPLETED', flush=True)


def main():
    evaluate_comparison({
        'old_best': ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_20261101/stage1_best.pth',
        'new_best': ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/stage1_best.pth',
    }, OUTPUT, 'stage1.json')


if __name__ == '__main__':
    main()
