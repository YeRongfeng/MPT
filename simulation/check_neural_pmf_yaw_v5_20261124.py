"""Recheck the existing 100 tasks with yaw-v5; CPU inference, no navigation.

Historical paths isolate checker changes. Fresh old/new PMF checkpoints use
the same CPU source draws, while Neural A* reuses its deterministic frozen path.
"""

import argparse
import gc
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

from baselines.common import evaluate_xy_path, infeasible_result
from path_meanflow.physics.stability_map import (STABILITY_MAP_SEMANTIC_VERSION, compute_map_yaw_bins,
                            compute_world_map_yaw_bins)
from deployment.inference import generate_path, load_inference_model
from path_meanflow.config import SAFETY_COST_CONFIG
from path_meanflow.perception.raster_inputs import forest_checkpoint_normals
from simulation.live_planning import build_live_task, live_stability_field, load_live_crop
from simulation.offline_pass_rates import summarize_pass_rates

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'simulation/ros_ws/runtime/forest_hab_teb100_repeat3_20261103'
SOURCE_SEED = 20260831


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def summarize(records):
    summary = summarize_pass_rates(records)
    fs = [r['found'] and r['finite_ok'] and r['forbidden_region_ok'] and r['stability_ok'] for r in records]
    summary['forbidden_and_stability_count'] = int(sum(fs))
    summary['forbidden_and_stability_rate'] = float(np.mean(fs))
    count = summary['found_count']
    summary['given_found'] = {
        'forbidden_rate': summary['forbidden_ok_count'] / count if count else None,
        'stability_rate': summary['stability_ok_count'] / count if count else None,
        'forbidden_and_stability_rate': sum(fs) / count if count else None,
        'joint_rate_1p6': summary['joint_ok_count_1p6'] / count if count else None,
        'joint_rate_2p1': summary['joint_ok_count_2p1'] / count if count else None,
    }
    return summary


def paired(left, right):
    assert [r['path_id'] for r in left] == [r['path_id'] for r in right]
    result = {}
    for metric, predicate in {
        'forbidden': lambda r: r['forbidden_region_ok'],
        'stability': lambda r: r['stability_ok'],
        'forbidden_and_stability': lambda r: r['forbidden_region_ok'] and r['stability_ok'],
    }.items():
        cells = {'both_pass': [], 'left_only_pass': [], 'right_only_pass': [], 'both_fail': []}
        for a, b in zip(left, right):
            aa = a['found'] and a['finite_ok'] and predicate(a)
            bb = b['found'] and b['finite_ok'] and predicate(b)
            key = 'both_pass' if aa and bb else 'left_only_pass' if aa else 'right_only_pass' if bb else 'both_fail'
            cells[key].append(a['path_id'])
        result[metric] = {k: {'count': len(v), 'task_ids': v} for k, v in cells.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT / 'simulation/diagnostics/neural_vs_pmf_yaw_v5_20261124'))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    manifest = json.loads((REFERENCE / 'manifest.json').read_text())
    specs = manifest['tasks']
    assert len(specs) == len({s['task_id'] for s in specs}) == 100
    layers = load_live_crop(REFERENCE / 'frozen_grid.npz')
    assert np.isclose(layers['mask'].mean(), manifest['map']['valid_fraction'])
    labels, field = live_stability_field(layers)
    with np.load(REFERENCE / 'shared_stability_map.npz') as data:
        old_field = data['cost_map'].copy()
    np.savez_compressed(output / 'new_stability_map.npz', cost_map=field, yaw_labels=labels,
                        semantic_version=STABILITY_MAP_SEMANTIC_VERSION)
    checkpoints = {
        'old_stage2_cpu': REFERENCE / 'frozen_stage2.pth',
        'new_stage1_cpu': ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/stage1_best.pth',
        'new_stage2_cpu': ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/stage2_best.pth',
    }
    protocol = dict(
        evidence_label='paired_existing_map_diagnostic_not_final', reference=str(REFERENCE),
        tasks=specs, task_count=100, protected_final_access=False,
        safety_cost_config=SAFETY_COST_CONFIG.to_dict(),
        stability_semantics=STABILITY_MAP_SEMANTIC_VERSION,
        stability_margin_m=0.0, training_margin_not_used=True,
        normal_frame='measured world ground normals independent of obstacle mask; missing slopes have no supported yaw',
        fresh_pmf_model_channels='measured world normals encoded as (-nx,-ny,nz) before canonicalization',
        mask='same existing physical-grid vehicle-center mask, no extra erosion',
        generation_device='cpu', sources_per_task=1, source_seed=SOURCE_SEED,
        cpu_source_note='fresh PMF rows share CPU draws; these differ from historical CUDA draws',
        curvature='common saved/resampled200-point XY finite differences; not analytic spline audit',
        archive_reproduction='verify found, 2D forbidden and stability on the archived field; record historical geometry-grader differences separately',
        checkpoints={k: str(v) for k, v in checkpoints.items()},
        new_training=False, new_navigation=False,
    )
    write(output / 'manifest.json', protocol)
    (output / 'yaw_criterion.py.txt').write_text(inspect.getsource(compute_map_yaw_bins) + '\n' +
                                               inspect.getsource(compute_world_map_yaw_bins))

    def score(spec, path, cost_map):
        task = build_live_task(REFERENCE / 'frozen_grid.npz', start=np.array(spec['start']),
                               goal=np.array(spec['goal']), task_id=spec['task_id'])
        task.cost_map = cost_map
        found = path is not None and len(path) >= 2 and np.isfinite(path).all()
        metrics = evaluate_xy_path(np.asarray(path), task, device='cpu') if found else infeasible_result('no_finite_path')
        return dict(metrics, found=bool(found), environment=task.environment,
                    path_id=spec['task_id'], source_index=0)

    all_records, summaries = {}, {}
    for method, prefix in [('path_meanflow', 'old_saved_stage2'), ('neural_astar', 'neural_astar_saved')]:
        old_records, new_records = [], []
        frozen = json.loads((REFERENCE / f'offline_{method}.json').read_text())['records']
        for spec in specs:
            stored = json.loads((REFERENCE / 'plans' / method / f'task_{spec["task_id"]:03d}.json').read_text())
            assert np.allclose(stored['start'], spec['start']) and np.allclose(stored['goal'], spec['goal'])
            path = stored.get('path') if stored.get('found') else None
            old_records.append(score(spec, path, old_field))
            new_records.append(score(spec, path, field))
        disagreements, geometry_changes = [], []
        for a, b, current in zip(old_records, frozen, new_records):
            assert a['path_id'] == b['path_id']
            for key in ('found', 'forbidden_region_ok', 'endpoint_yaw_ok', 'curvature_ok'):
                assert a[key] == current[key], (prefix, a['path_id'], key)
            for key in ('found', 'forbidden_region_ok', 'stability_ok', 'endpoint_yaw_ok', 'curvature_ok'):
                if bool(a[key]) != bool(b[key]):
                    group = geometry_changes if key in ('endpoint_yaw_ok', 'curvature_ok') else disagreements
                    group.append({'task_id': a['path_id'], 'field': key, 'actual': a[key], 'saved': b[key]})
        write(output / f'{prefix}_historical_reproduction.json', {
            'mismatches': disagreements, 'count': len(disagreements),
            'archived_geometry_grader_differences': geometry_changes,
        })
        assert not disagreements, (prefix, disagreements[:3])
        for rule, records in [('old_rule', old_records), ('new_rule', new_records)]:
            key = prefix + '__' + rule
            all_records[key] = records
            summaries[key] = summarize(records)
            write(output / f'{key}.json', {'summary': summaries[key], 'records': records})
            print(key, json.dumps(summaries[key]), flush=True)

    device = torch.device('cpu')
    checkpoint_normals = forest_checkpoint_normals(layers['measured_world_normals'])
    for name, checkpoint_path in checkpoints.items():
        started = time.monotonic()
        model, checkpoint = load_inference_model(checkpoint_path, device)
        for key in ('stability_h_meters', 'stability_a_meters', 'stability_b_meters', 'vehicle_radius_meters', 'curvature_limit'):
            assert checkpoint['safety_cost_config'][key] == getattr(SAFETY_COST_CONFIG, key)
        records, paths = [], []
        for n, spec in enumerate(specs):
            path, curvature = generate_path(model, checkpoint, device, checkpoint_normals, layers['mask'],
                                           spec['start'], spec['goal'], seed=SOURCE_SEED, path_id=spec['task_id'])
            np.testing.assert_allclose(path[[0, -1], :2], np.array([spec['start'], spec['goal']])[:, :2], atol=3e-5)
            records.append(score(spec, path, field))
            paths.append(path)
            if (n + 1) % 20 == 0:
                print(name, n + 1, '/100', round(time.monotonic() - started, 1), 's', flush=True)
        all_records[name] = records
        summaries[name] = summarize(records)
        write(output / f'{name}.json', {'summary': summaries[name], 'records': records})
        np.savez_compressed(output / f'{name}_paths.npz', path=np.array(paths))
        print(name, json.dumps(summaries[name]), flush=True)
        del model, checkpoint
        gc.collect()

    pairs = {
        name + '_vs_neural': paired(all_records[name], all_records['neural_astar_saved__new_rule'])
        for name in checkpoints
    }
    pairs['new_stage2_vs_new_stage1'] = paired(all_records['new_stage2_cpu'], all_records['new_stage1_cpu'])
    write(output / 'paired_tasks.json', pairs)
    write(output / 'summary.json', summaries)
    print('COMPLETED', output, flush=True)


if __name__ == '__main__':
    main()
