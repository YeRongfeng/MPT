"""Isolate requested heading effects with the same spline fitter and XY route.

Only heading definitions change. This ablation is not a second full-task
baseline: free-heading outputs need not satisfy the original requested poses.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from baselines.vehicle_path_backend import VehiclePathBackend
from simulation.live_planning import load_live_crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', required=True)
    args = parser.parse_args()
    root = Path(args.comparison)
    output = root / 'heading_effect'
    output.mkdir(exist_ok=False)
    manifest = json.loads((root / 'manifest.json').read_text())
    reference = Path(manifest['task_manifest']).parent
    project = Path(__file__).resolve().parents[1]
    fixed = json.loads((root / 'neural_astar_fitted.json').read_text())['records']
    assert len(fixed) == 100
    # The original frozen comparison used the archived November 24 map.
    field_path = (root / manifest['stability_map_file'] if 'stability_map_file' in manifest
                  else project / 'simulation/diagnostics/neural_vs_pmf_yaw_v5_20261124/new_stability_map.npz')
    with np.load(field_path) as data:
        field = data['cost_map'].copy()
    torch.set_num_threads(1)
    backend = VehiclePathBackend(field, load_live_crop(reference / 'frozen_grid.npz')['mask'], max_iterations=0)
    (output / 'manifest.json').write_text(json.dumps({
        'scope': 'paired same XY route, same fitter, no correction, only endpoint heading constraints changed',
        'task_count': 100, 'free_heading_rule': 'first/last nonzero raw-route tangent',
        'requested_heading_rule': 'original frozen task start/goal yaw',
        'curvature_limit': 1.6, 'fit_regularization_ladder': list(backend.representation.demonstration_fit_smoothness_weights),
        'raw_route_source': str(root / 'paths'), 'protected_final_access': False,
        'stability_map_file': str(field_path),
    }, indent=2) + '\n')
    rows = []
    predicates = {
        'forbidden': lambda r: r['forbidden_region_ok'],
        'stability': lambda r: r['stability_ok'],
        'forbidden_and_stability': lambda r: r['forbidden_region_ok'] and r['stability_ok'],
        'curvature1p6': lambda r: r['max_curvature'] <= 1.6 + 1e-6,
    }
    for spec, requested in zip(manifest['tasks'], fixed):
        task_id = spec['task_id']
        assert requested['path_id'] == task_id
        with np.load(root / 'paths' / f'neural_astar_{task_id:03d}.npz') as data:
            path = data['raw_path']
        segments = np.diff(path[:, :2], axis=0)
        segments = segments[np.linalg.norm(segments, axis=1) > 1e-8]
        start, goal = np.array(spec['start']), np.array(spec['goal'])
        native_yaw = np.arctan2(segments[[0, -1], 1], segments[[0, -1], 0])
        errors = np.abs(np.arctan2(np.sin(native_yaw - [start[2], goal[2]]), np.cos(native_yaw - [start[2], goal[2]])))
        start[2], goal[2] = native_yaw
        state, diagnostics, _ = backend.fit(path, start, goal)
        free, free_path = backend.evaluate(state, start, goal)
        rows.append({'task_id': task_id, 'native_heading_error_rad': errors.tolist(),
                     'free_heading': {name: bool(fn(free)) for name, fn in predicates.items()},
                     'requested_heading': {name: bool(fn(requested)) for name, fn in predicates.items()}})
        np.savez_compressed(output / f'free_heading_{task_id:03d}.npz', path=free_path)
    summary = {}
    for name in predicates:
        a = np.array([r['free_heading'][name] for r in rows])
        b = np.array([r['requested_heading'][name] for r in rows])
        summary[name] = {'free_count': int(a.sum()), 'requested_count': int(b.sum()),
                         'lost_after_imposing_heading': int((a & ~b).sum()),
                         'gained_after_imposing_heading': int((~a & b).sum())}
    summary['raw_route_endpoint_yaw_pass_count'] = sum(max(r['native_heading_error_rad']) <= .35 for r in rows)
    (output / 'results.json').write_text(json.dumps({'summary': summary, 'records': rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
