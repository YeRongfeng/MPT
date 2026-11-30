"""Frozen same-SE(2)-task frontend comparison, with one common vehicle backend.

CPU only; no training, ROS, navigation, task replacement, or final-test access.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from baselines.common import evaluate_xy_path
from baselines.neural_astar_cpu_worker import NeuralAstarCPUWorker
from baselines.path_meanflow import load_path_meanflow, plan_path_meanflow
from baselines.vehicle_path_backend import VehiclePathBackend
from dataLoader_dit import STABILITY_MAP_SEMANTIC_VERSION
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG
from simulation.live_planning import build_live_task, live_stability_field, load_live_crop
from simulation.offline_pass_rates import summarize_pass_rates

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'simulation/ros_ws/runtime/forest_hab_teb100_repeat3_20261103'


def write(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n')


def summary(rows):
    result = summarize_pass_rates(rows)
    fs = [r['found'] and r['finite_ok'] and r['forbidden_region_ok'] and r['stability_ok'] for r in rows]
    result['forbidden_and_stability_rate'] = float(np.mean(fs))
    result['returned_feasible_rate'] = result['joint_ok_rate_1p6']
    result['candidate_generation_rate'] = result['found_rate']
    for key in ('frontend_s', 'fit_s', 'correction_s', 'total_query_s'):
        values = [r[key] for r in rows]
        result[key] = {'mean': float(np.mean(values)), 'median': float(np.median(values)),
                       'p95': float(np.quantile(values, .95))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT / 'baselines/evaluation_results/matched_se2_20261124'))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'paths').mkdir()
    torch.set_num_threads(1)
    source = json.loads((REFERENCE / 'manifest.json').read_text())
    specs = source['tasks']
    assert len(specs) == len({s['task_id'] for s in specs}) == 100
    _, field = live_stability_field(load_live_crop(REFERENCE / 'frozen_grid.npz'))
    np.savez_compressed(output / 'stability_map.npz', cost_map=field,
                        semantic_version=STABILITY_MAP_SEMANTIC_VERSION)
    tasks = [build_live_task(REFERENCE / 'frozen_grid.npz', start=np.asarray(s['start']),
                            goal=np.asarray(s['goal']), task_id=s['task_id']) for s in specs]
    for task in tasks:
        task.cost_map = field
    assert all(np.array_equal(task.mask, tasks[0].mask) for task in tasks)
    started = time.perf_counter()
    backend = VehiclePathBackend(field, tasks[0].mask, max_iterations=80)
    setup_s = time.perf_counter() - started
    # Defined from inputs alone, before either frontend is evaluated. This is a
    # necessary endpoint condition, not a claim that a full feasible path exists.
    endpoint_rows = []
    for spec, task in zip(specs, tasks):
        poses = torch.tensor(np.stack((task.start, task.goal)), dtype=torch.float32)
        margins = _sample_cost_map_at_xy_yaw(poses[None, :, :2], poses[None, :, 2],
                                             torch.from_numpy(field), MAP_CONFIG.cost_map_info(), 'cpu')[0]
        endpoint_rows.append({'task_id': spec['task_id'], 'start_stability_margin': float(margins[0]),
                              'goal_stability_margin': float(margins[1]),
                              'exact_endpoint_admissible': bool((margins > 0).all())})
    eligible = {r['task_id'] for r in endpoint_rows if r['exact_endpoint_admissible']}
    checkpoint = ROOT / 'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/stage2_best.pth'
    protocol = {
        'evidence_label': 'same_map_controlled_backend_diagnostic_not_native_neural_astar_not_final',
        'task_manifest': str(REFERENCE / 'manifest.json'), 'tasks': specs, 'all_task_denominator': 100,
        'endpoint_subset_rule': 'fixed requested start/goal yaw, new stability margin strictly positive; no output-based filtering',
        'endpoint_admissible_task_ids': sorted(eligible), 'endpoint_admissible_denominator': len(eligible),
        'requested_heading': 'exact start and goal tangent yaw, enforced by four boundary controls',
        'output_space': 'same26-control cubic B-spline,44 free coordinates for both frontends',
        'fitting': 'same existing deterministic curvature-aware fit_demonstration with requested task poses',
        'fit_regularization_ladder': list(backend.representation.demonstration_fit_smoothness_weights),
        'hard_curvature_audit': 'same analytic1001-point audit for both fitted outputs',
        'optimization_curvature_limit': 1.6, 'additional_report_limit': 2.1,
        'hard_stability_margin_m': 0.0, 'soft_optimizer_stability_margin_m': 0.15,
        'mask': 'same physical vehicle-center mask; no second erosion; unknown forbidden',
        'safety_cost_config': SAFETY_COST_CONFIG.to_dict(), 'stability_semantics': STABILITY_MAP_SEMANTIC_VERSION,
        'stability_map_file': 'stability_map.npz',
        'stability_map_source': 'measured world ground normals independent of obstacle mask',
        'correction': {'routine': 'existing apply_privileged_path_correction', 'max_iterations': 80,
                       'optimizer': 'Adam', 'lr': .05, 'grad_clip_norm': 5.0, 'proposal_weight': .002,
                       'proximity_metric': 'physical_path_mse', 'robust_identity_margin': 0.0,
                       'early_stop': 'skip correction if initial fitted candidate passes all hard constraints',
                       'parameters': 'existing defaults, fixed before benchmark; no parameter sweep'},
        'information': 'both backends receive same observed map-derived stability field and mask',
        'device': 'cpu', 'threads': 1, 'warmup_calls_per_frontend': 3,
        'source_seed': 20260831, 'sources_per_task': 1,
        'checkpoints': {'pmf': str(checkpoint), 'neural_astar': str(REFERENCE / 'frozen_neural_astar.pth')},
        'timing': 'same CPU, resident models; includes frontend compute, fitting and correction, excludes worker IPC/offline audit/serialization/model load/shared map setup',
        'runtime_isolation': 'official Neural A* timm0.1.20 runs in a resident subprocess; PMF keeps its own runtime',
        'shared_backend_setup_s': setup_s,
        'method_order': 'counterbalanced by task parity', 'new_training': False, 'new_navigation': False,
        'protected_final_access': False, 'historical_results_overwritten': False,
    }
    write(output / 'manifest.json', protocol)
    write(output / 'endpoint_admissibility.json', endpoint_rows)
    load_path_meanflow(str(checkpoint), device='cpu')
    neural_worker = NeuralAstarCPUWorker(REFERENCE, output / 'neural_runtime.log')
    planners = {
        'pmf': lambda task: plan_path_meanflow(task, checkpoint=str(checkpoint), source_seed=20260831, device='cpu'),
        'neural_astar': neural_worker.plan,
    }
    for _ in range(3):
        planners['pmf'](tasks[0])  # Neural worker performs the same warmup on startup.
    records = {name + '_' + stage: [] for name in planners for stage in ('raw', 'fitted', 'corrected')}
    run_started = time.monotonic()
    for index, (spec, task) in enumerate(zip(specs, tasks)):
        order = ('pmf', 'neural_astar') if index % 2 == 0 else ('neural_astar', 'pmf')
        for name in order:
            tick = time.perf_counter()
            native = planners[name](task)
            frontend_s = native.get('frontend_compute_s', time.perf_counter() - tick)
            if not native['found']:
                raise RuntimeError(f'Unexpected no-path frontend output: {name}, task {spec["task_id"]}')
            raw_path = np.asarray(native['path'])
            raw_metrics = evaluate_xy_path(raw_path, task, device='cpu')
            common = {'environment': task.environment, 'path_id': task.path_id, 'source_index': 0,
                      'found': True, 'frontend_s': frontend_s,
                      'exact_endpoint_admissible': task.path_id in eligible}
            records[name + '_raw'].append(dict(raw_metrics, **common, fit_s=0.0,
                                               correction_s=0.0, total_query_s=frontend_s))
            state, fit_diagnostics, fit_s = backend.fit(raw_path, task.start, task.goal)
            fit_metrics, fit_path = backend.evaluate(state, task.start, task.goal)
            records[name + '_fitted'].append(dict(fit_metrics, **common, fit_s=fit_s,
                correction_s=0.0, total_query_s=frontend_s + fit_s,
                fit_diagnostics=fit_diagnostics, optimizer_steps=0))
            corrected, steps, correction_s = backend.correct(state, task.start, task.goal)
            final_metrics, final_path = backend.evaluate(corrected, task.start, task.goal)
            records[name + '_corrected'].append(dict(final_metrics, **common, fit_s=fit_s,
                correction_s=correction_s, total_query_s=frontend_s + fit_s + correction_s,
                fit_diagnostics=fit_diagnostics, optimizer_steps=steps))
            np.savez_compressed(output / 'paths' / f'{name}_{task.path_id:03d}.npz',
                                raw_path=raw_path, fitted_path=fit_path, corrected_path=final_path,
                                fitted_state=state.numpy(), corrected_state=corrected.numpy())
        for key, rows in records.items():
            write(output / f'{key}.json', {'records': rows})
        write(output / 'progress.json', {'completed_tasks': index + 1, 'total_tasks': 100,
                                         'elapsed_s': time.monotonic() - run_started})
        if (index + 1) % 10 == 0:
            print('tasks', index + 1, '/100', round(time.monotonic() - run_started, 1), 's', flush=True)
    neural_worker.close()
    summaries = {key: summary(rows) for key, rows in records.items()}
    subset = {key: summary([r for r in rows if r['path_id'] in eligible]) for key, rows in records.items()}
    write(output / 'summary.json', {'all100_tasks': summaries, 'endpoint_admissible_tasks': subset})
    print(json.dumps({k: {'forbidden': v['forbidden_ok_rate'], 'stability': v['stability_ok_rate'],
                          'joint1p6': v['joint_ok_rate_1p6'], 'joint2p1': v['joint_ok_rate_2p1'],
                          'median_query_s': v['total_query_s']['median']} for k, v in summaries.items()}, indent=2), flush=True)
    print('COMPLETED', output, flush=True)


if __name__ == '__main__':
    main()
