"""Read-only checkpoint/curvature audit; never changes the running replay."""
import json
from pathlib import Path

import numpy as np
import torch

from baselines.common import evaluate_xy_path
from baselines.path_meanflow import load_path_meanflow, plan_path_meanflow
from simulation.live_planning import build_live_task
from simulation.offline_pass_rates import curvature_pass
from simulation.run_teb100_20261103 import ROOT, RUN, write

OUTPUT = ROOT/'simulation/diagnostics/teb100_model_difference_20261104'


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=False)
    manifest = json.loads((RUN/'manifest.json').read_text())
    with np.load(RUN/'shared_stability_map.npz') as archive:
        cost_map = archive['cost_map'].copy()
    checkpoints = dict(old_20261028=ROOT/'data/path_meanflow_forest_map_stage2_20261028/stage2_best.pth',
                       current_20261101=RUN/'frozen_stage2.pth')
    write(OUTPUT/'manifest.json', dict(evidence_label='matched_input_checkpoint_diagnostic_not_final',
        task_manifest=str(RUN/'manifest.json'), checkpoint_paths={k:str(v) for k,v in checkpoints.items()},
        source_seed=20260831, shared_checker_geometry='current frozen15:9:9.1 field',
        shared_mask='same frozen Gazebo20m mask', new_training=False, new_navigation=False,
        protocol_of_running_experiment_unchanged=True))
    summaries = {}
    for name, checkpoint in checkpoints.items():
        model, _, _ = load_path_meanflow(str(checkpoint), device='cuda')
        original_evaluate = model.evaluate_trajectory_state
        audit = []

        def capture(state, start, goal):
            audit.append(model.audit_trajectory_state_curvature(state, start, goal)[0].detach().cpu().numpy())
            return original_evaluate(state, start, goal)

        model.evaluate_trajectory_state = capture
        records = []
        for spec in manifest['tasks']:
            task = build_live_task(RUN/'frozen_grid.npz', start=np.asarray(spec['start']),
                goal=np.asarray(spec['goal']), task_id=spec['task_id'])
            task.cost_map = cost_map
            with torch.no_grad():
                result = plan_path_meanflow(task, checkpoint=str(checkpoint), source_seed=20260831, device='cuda')
            metrics = evaluate_xy_path(result['path'], task, device='cpu')
            replay_error = None
            if name == 'current_20261101':
                saved = json.loads((RUN/'plans/path_meanflow'/f'task_{spec["task_id"]:03d}.json').read_text())
                replay_error = float(np.abs(np.asarray(saved['path'])-result['path']).max())
                if replay_error > 1e-4:
                    raise RuntimeError(f'Current checkpoint replay differs from frozen path: {spec["task_id"]}, {replay_error}')
            records.append(dict(task_id=spec['task_id'], path=np.asarray(result['path']).tolist(),
                replay_max_abs_error=replay_error, forbidden_ok=bool(metrics['forbidden_region_ok']),
                stability_ok=bool(metrics['stability_ok']), yaw_ok=bool(metrics['endpoint_yaw_ok']),
                max_curvature_xy200=float(metrics['max_curvature']),
                max_curvature_analytic200=float(np.abs(result['curvature']).max()),
                max_curvature_analytic1001=float(np.abs(audit[-1]).max()), audit_points=int(len(audit[-1]))))
            if len(records)%20 == 0:
                print(name, len(records), flush=True)
        model.evaluate_trajectory_state = original_evaluate
        summary = dict(tasks=len(records), forbidden_ok=sum(r['forbidden_ok'] for r in records),
            stability_ok=sum(r['stability_ok'] for r in records), yaw_ok=sum(r['yaw_ok'] for r in records))
        for mode in ['xy200', 'analytic200', 'analytic1001']:
            maxima = [r['max_curvature_'+mode] for r in records]
            for limit in [1.6,2.1]:
                flags = curvature_pass(maxima, limit)
                summary[f'{mode}_curvature_pass_{limit}'] = int(flags.sum())
                summary[f'{mode}_joint_pass_{limit}'] = sum(bool(f) and r['forbidden_ok'] and r['stability_ok'] and r['yaw_ok'] for f,r in zip(flags,records))
        write(OUTPUT/(name+'.json'), dict(summary=summary, records=records))
        summaries[name] = summary
    write(OUTPUT/'comparison.json', dict(complete=True, methods=summaries,
        scope='same100 tasks/source noise/mask and current physical field, different trained checkpoints; no causal attribution to h/a/b alone'))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
