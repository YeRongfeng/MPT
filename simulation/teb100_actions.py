"""GPU planning and shared offline checks for the frozen TEB100 experiment."""
import argparse
import json
import os
import shlex
import subprocess

import numpy as np
import torch

from simulation.run_teb100_20261103 import ROOT, RUN, METHODS, SEED, PYTHON, write


def candidates():
    from simulation.preliminary_batch import generate_manifest
    from path_meanflow.config import SAFETY_COST_CONFIG
    manifest = generate_manifest(RUN/'frozen_grid.npz', count=200, seed=SEED,
        min_distance_m=4., max_distance_m=12., boundary_margin_m=1.)
    manifest['evidence_label'] = 'frozen_simulation_candidates_before_placement_or_planning'
    write(RUN/'candidates.json', manifest)
    write(RUN/'frozen_safety_cost_config.json', SAFETY_COST_CONFIG.to_dict())
    checkpoint = torch.load(RUN/'frozen_stage2.pth', map_location='cpu', weights_only=False)
    if checkpoint['safety_cost_config'] != SAFETY_COST_CONFIG.to_dict():
        raise RuntimeError('Current physical parameters differ from the frozen Stage2 checkpoint')
    print('Frozen200 candidate tasks and checked Stage2 physical parameters', flush=True)


def plan_one(method):
    from simulation.preliminary_batch import plan_manifest
    torch.set_num_threads(1)
    device = 'cuda' if method in ('path_meanflow', 'neural_astar') else 'cpu'
    if method == 'path_meanflow':
        from baselines.path_meanflow import load_path_meanflow
        load_path_meanflow(str(RUN/'frozen_stage2.pth'), device=device)
    elif method == 'neural_astar':
        import baselines.neural_astar as neural
        neural.DEFAULT_CHECKPOINT = RUN/'frozen_neural_astar.pth'
        neural.load_neural_astar(neural.DEFAULT_CHECKPOINT, device=device)
    elif method == 'uneven_planner':
        import baselines.uneven as uneven
        uneven.RUNTIME = RUN/'planner_runtime/uneven'
    plan_manifest(RUN/'manifest.json', method=method, output_dir=RUN/'plans',
        checkpoint=RUN/'frozen_stage2.pth', source_seed=20260831, device=device, resume=True)


def plan():
    counts = {}
    for index, method in enumerate(METHODS):
        lines = ['set -euo pipefail', 'unset LD_LIBRARY_PATH', 'set +u', 'source /opt/ros/noetic/setup.bash']
        if method == 'uneven_planner':
            lines.append('source '+str(ROOT/'baselines/uneven_planner_ws/devel/setup.bash'))
        if method == 't_hybrid_astar':
            lines.append('source '+str(ROOT/'baselines/t_hybrid_ws/devel/setup.bash'))
        ros_home = RUN/'planner_ros'/method
        ros_home.mkdir(parents=True, exist_ok=True)
        lines += ['set -u', 'ulimit -c 0',
            'export LD_LIBRARY_PATH=/home/sdu/miniconda3/envs/vim/lib:${LD_LIBRARY_PATH:-}',
            'export ROS_HOME='+shlex.quote(str(ros_home)),
            'export ROS_LOG_DIR='+shlex.quote(str(ros_home/'log')),
            f'export MPT_ROS_MASTER_PORT={16200+index*10}',
            f'export ROS_MASTER_URI=http://127.0.0.1:{16200+index*10}',
            'export ROS_IP=127.0.0.1', 'export ROS_HOSTNAME=localhost',
            'exec '+shlex.join([PYTHON, '-u', '-m', 'simulation.teb100_actions', 'plan-one', '--method', method])]
        path = RUN/f'plan_{method}.sh'; path.write_text('\n'.join(lines)+'\n')
        print('Planning '+method, flush=True)
        with (RUN/f'plan_{method}.log').open('a') as log:
            subprocess.run(['/bin/bash', str(path)], stdout=log, stderr=subprocess.STDOUT, check=True)
        outputs = list((RUN/'plans'/method).glob('task_*.json'))
        if len(outputs) != 100:
            raise RuntimeError(f'{method}: expected100 planning records, got{len(outputs)}')
        rows = [json.loads(p.read_text()) for p in outputs]
        fatal = [r for r in rows if r.get('failure_reason') in (
            'planner_exception', 'ros_node_died', 't_hybrid_ros_not_built', 't_hybrid_ros_node_timeout')
            or str(r.get('failure_reason', '')).startswith(('ros_exit_', 't_hybrid_roslaunch_exit_', 't_hybrid_exit_'))]
        if fatal:
            raise RuntimeError(f'{method}: infrastructure errors in planning; inspect plan log')
        counts[method] = sum(bool(r.get('found') and r.get('path')) for r in rows)
        write(RUN/'planning_progress.json', counts)
    write(RUN/'planning_complete.json', dict(found_by_method=counts,
        replays=sum(counts.values())*3, no_path_task_replays=(400-sum(counts.values()))*3,
        denominator_all_task_replays=1200))


def offline():
    from baselines.common import evaluate_xy_path, infeasible_result
    from path_meanflow.config import SAFETY_COST_CONFIG
    from simulation.live_planning import build_live_task, live_stability_field, load_live_crop
    from simulation.offline_pass_rates import summarize_pass_rates
    torch.set_num_threads(1)
    manifest = json.loads((RUN/'manifest.json').read_text())
    layers = load_live_crop(RUN/'frozen_grid.npz')
    _, cost_map = live_stability_field(layers)
    np.savez_compressed(RUN/'shared_stability_map.npz', cost_map=cost_map,
        physical_parameters=np.asarray([SAFETY_COST_CONFIG.stability_h_meters,
            SAFETY_COST_CONFIG.stability_a_meters, SAFETY_COST_CONFIG.stability_b_meters]))
    summaries = {}
    for method in METHODS:
        records = []
        for spec in manifest['tasks']:
            task = build_live_task(RUN/'frozen_grid.npz', start=np.asarray(spec['start']),
                goal=np.asarray(spec['goal']), task_id=spec['task_id'])
            task.cost_map = cost_map
            result = json.loads((RUN/'plans'/method/f'task_{spec["task_id"]:03d}.json').read_text())
            found = bool(result.get('found') and result.get('path'))
            metrics = evaluate_xy_path(np.asarray(result['path']), task, device='cpu') if found else infeasible_result(result.get('failure_reason'))
            record = dict(metrics, environment=task.environment, path_id=task.path_id, source_index=0,
                found=found, finite_ok=bool(metrics.get('finite_ok', False)), max_curvature=metrics.get('max_curvature', float('inf')))
            records.append(record)
        write(RUN/f'offline_{method}.json', dict(records=records, summary=summarize_pass_rates(records)))
        summaries[method] = summarize_pass_rates(records)
    write(RUN/'offline_comparison.json', dict(methods=summaries,
        checker='same saved200-point XY finite-difference curvature for all methods; not analytic training audit',
        constraints='obstacle/boundary, physical stability15:9:9.1 with margin0, curvature1.6 and2.1; endpoint yaw separately',
        task_denominator=100))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['candidates', 'plan', 'plan-one', 'offline'])
    parser.add_argument('--method', choices=METHODS)
    args = parser.parse_args()
    if args.action == 'plan-one':
        plan_one(args.method)
    else:
        globals()[args.action]()
