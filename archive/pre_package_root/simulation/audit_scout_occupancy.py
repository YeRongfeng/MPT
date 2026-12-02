"""Read-only reconstruction of actual planner occupancy and diagnostic layers."""
import argparse
import ast
from collections import Counter
import copy
import json
import math
from pathlib import Path
import pickle
import re

import numpy as np
from scipy.ndimage import label
import torch

from geometry.scout import SCOUT_GEOMETRY, footprint_yaw_map, stability_yaw_map
from geometry.scout_generation import ScoutGenerationAudit, compute_scout_yaw_bins


GENERATOR = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/terrain_dataset_generator.py')


def legacy_rule(new_geometry=False):
    function = copy.deepcopy(next(n for n in ast.parse(GENERATOR.read_text()).body
                                  if isinstance(n, ast.FunctionDef) and n.name == 'compute_map_yaw_bins'))
    if new_geometry:
        values = {'h': 100*SCOUT_GEOMETRY.com_height_flat_ground_m,
                  'min_edge': 100*SCOUT_GEOMETRY.contact_center_half_x_m,
                  'max_edge': 100*SCOUT_GEOMETRY.contact_center_half_y_m}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in values:
                        node.value = ast.Constant(values[target.id])
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = {'torch': torch, 'np': np, 'math': math}
    exec(compile(module, str(GENERATOR), 'exec'), namespace)
    return namespace['compute_map_yaw_bins']


def connectivity(mask):
    components, count = label(mask)  # Four-neighbour XY connectivity, not vehicle dynamics.
    sizes = np.bincount(components.ravel())[1:]
    largest = int(sizes.max()) if count else 0
    return {'components': count, 'free_cells': int(mask.sum()), 'largest_cells': largest,
            'largest_fraction_of_map': largest/mask.size,
            'largest_fraction_of_free': largest/int(mask.sum()) if mask.any() else 0.}, components


def stats(free):
    free = np.asarray(free, bool)
    return {'occupied_state_fraction': float((~free).mean()),
            'xy_all_yaws_occupied_fraction': float((~free.any(-1)).mean()),
            'xy_any_yaw_occupied_fraction': float((~free.all(-1)).mean()),
            'free_yaw_count_quantiles': np.percentile(free.sum(-1), [0, 25, 50, 75, 100]).tolist()}


def audit(pilot, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads((pilot/'plan.json').read_text())
    yaw_resolution = plan['scope']['planner_parameters']['uneven_map']['yaw_resolution']
    sender_bins = math.ceil(2*np.pi/yaw_resolution)
    yaw_extent = 2*np.pi+.05  # Existing UnevenMap constructor, not a new setting.
    receiver_bins = math.ceil(yaw_extent/yaw_resolution)
    receiver_origin = -yaw_extent/2
    theta = receiver_origin+(np.arange(receiver_bins)+.5)*yaw_resolution
    source_index = np.floor(np.mod(theta+np.pi, 2*np.pi)*sender_bins/(2*np.pi)).astype(int)
    old_rule, geometry_only = legacy_rule(), legacy_rule(True)
    rows = []
    fig, axes = plt.subplots(len(plan['jobs']), 3, figsize=(15, 5*len(plan['jobs'])), squeeze=False)
    for job, panels in zip(plan['jobs'], axes):
        directory = Path(job['directory'])
        env = directory/'dataset/train'/f"env{job['environment_id']:06d}"
        with (env/'map.p').open('rb') as handle:
            metadata = pickle.load(handle)
        t = metadata['tensor']
        grid = {name: t[..., i] for i, name in enumerate(('elevation', 'normal_x', 'normal_y', 'normal_z'))}
        grid.update({key: metadata[key] for key in ('bounds', 'resolution', 'valid_mask', 'observed_mask')})
        with np.load(env/metadata['collision_points_file']) as cloud:
            world = ScoutGenerationAudit(grid, cloud['points'], metadata['generation_contract'])
        normal_channels = tuple(world.normals[..., i].copy() for i in range(3))
        physical = stability_yaw_map(world.normals, sender_bins) > 0
        capped = compute_scout_yaw_bins(*normal_channels, sender_bins) > .5
        known_footprint = footprint_yaw_map(world.known, world.resolution, sender_bins)
        residual = world.points[:, 2]-world.sample(world.elevation, world.points[:, :2])
        low = (residual > .05) & (residual < .6)
        ij = np.floor((world.points[:, :2]-[world.bounds[0], world.bounds[2]])/world.resolution).astype(int)
        h, w = world.known.shape
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        blocked = np.zeros((h, w), bool)
        selected = ij[low & inside]
        blocked[selected[:, 1], selected[:, 0]] = True
        cleared = footprint_yaw_map(world.known & ~blocked, world.resolution, sender_bins)
        sent_free = world.planner_occupancy(sender_bins) > .5
        np.testing.assert_array_equal(sent_free, cleared & capped)
        actual_free = sent_free[..., source_index]
        log = (directory/'generation.log').read_text()
        match = re.search(r'occupied_se2=(\d+), occupied_xy=(\d+), yaw=63->64', log)
        if match is None:
            raise ValueError('No actual planner occupancy acknowledgement in '+str(directory))
        observed = [int((~actual_free).sum()), int((~actual_free.all(-1)).sum())]
        if observed != [int(match[1]), int(match[2])]:
            raise AssertionError(f'Reconstructed occupancy differs from actual planner: {observed}, {match.groups()}')
        old_free = old_rule(*normal_channels, sender_bins).numpy() > .5
        hab_only = geometry_only(*normal_channels, sender_bins).numpy() > .5
        layers = {'legacy_formula_old_hab': stats(old_free),
                  'legacy_formula_only_hab_replaced': stats(hab_only),
                  'physical_support_only': stats(physical),
                  'physical_support_plus_39deg': stats(capped),
                  'known_footprint_only': stats(known_footprint),
                  'known_and_low_obstacle_footprint': stats(cleared),
                  'actual_sent_free_63': stats(sent_free), 'actual_received_free_64': stats(actual_free)}
        strict_conn, strict_labels = connectivity(actual_free.all(-1))
        relaxed_conn, relaxed_labels = connectivity(actual_free.any(-1))
        manifest = json.loads((directory/'dataset/experiment_manifest.json').read_text())
        endpoints = []
        parts = re.split(r'Generating path_\d+ .*planning attempt=(\d+),', log)
        astar_fail = {int(parts[i]) for i in range(1, len(parts), 2) if 'A* planning failed:' in parts[i+1]}
        for attempt in manifest['attempts']:
            pair = []
            for key in ('start_pose', 'target_pose'):
                pose = np.asarray(attempt[key])
                col, row = np.floor((pose[:2]-[world.bounds[0], world.bounds[2]])/world.resolution).astype(int)
                yaw = int(np.floor((pose[2]-receiver_origin)/yaw_resolution))
                pair.append({'pose': pose.tolist(), 'received_state_free': bool(actual_free[row, col, yaw]),
                             'all_yaw_free_xy_component': int(strict_labels[row, col]),
                             'any_yaw_free_xy_component': int(relaxed_labels[row, col])})
            endpoints.append({'attempt_id': attempt['attempt_id'], 'astar_reported_no_path': attempt['attempt_id'] in astar_fail,
                              'same_all_yaw_free_xy_component': pair[0]['all_yaw_free_xy_component'] > 0 and pair[0]['all_yaw_free_xy_component'] == pair[1]['all_yaw_free_xy_component'],
                              'same_any_yaw_free_xy_component': pair[0]['any_yaw_free_xy_component'] > 0 and pair[0]['any_yaw_free_xy_component'] == pair[1]['any_yaw_free_xy_component'],
                              'endpoints': pair})
        row_report = {'name': job['name'], 'shape_received_hwy': list(actual_free.shape),
            'actual_logged_occupied_state_count': observed[0], 'actual_logged_occupied_xy_count': observed[1],
            'reconstruction_matches_runtime_counts': True, 'layers': layers,
            'known_xy_fraction': float(world.known.mean()), 'low_return_blocked_xy_fraction': float(blocked.mean()),
            'all_yaw_free_xy_connectivity': strict_conn, 'any_yaw_free_xy_connectivity': relaxed_conn,
            'endpoints': endpoints, 'endpoint_states_all_free': all(e['received_state_free'] for p in endpoints for e in p['endpoints'])}
        rows.append(row_report)
        np.savez_compressed(output/(job['name']+'_occ.npz'), sent_occupied_hwy=~sent_free,
            received_occupied_hwy=~actual_free, received_occupied_xy=~actual_free.all(-1),
            cpp_occupied_flat=(~actual_free).transpose(1, 0, 2).ravel(), legacy_occupied_hwy=~old_free,
            physical_support_free_hwy=physical, known=world.known, low_return_blocked=blocked)
        for panel, values, title in zip(panels, [(~old_free).mean(-1), (~actual_free).mean(-1), (~actual_free.all(-1)).astype(float)],
            ['Legacy stability occupancy / yaw', 'Actual received occupancy / yaw', 'Occupied if ANY yaw blocked (strict XY)']):
            picture = panel.imshow(values, origin='lower', extent=world.bounds, cmap='gray_r', vmin=0, vmax=1)
            panel.set_title(job['name']+'\n'+title)
            panel.set_xlabel('x (m)'); panel.set_ylabel('y (m)')
        for pair in endpoints:
            if pair['astar_reported_no_path']:
                for suffix, ep in zip(('S', 'G'), pair['endpoints']):
                    x, y, _ = ep['pose']
                    panels[2].plot(x, y, 'o', color='red', markersize=5)
                    panels[2].annotate(str(pair['attempt_id'])+suffix, (x, y), color='red', fontsize=8)
        fig.colorbar(picture, ax=list(panels), fraction=.02, pad=.02, label='0 free (white), 1 occupied (black)')
    fig.subplots_adjust(wspace=.28, hspace=.35, right=.91)
    fig.savefig(output/'occupancy.png', dpi=150)
    plt.close(fig)
    report = {'evidence_label': 'saved_occupancy_diagnostic_not_new_planning_or_training',
        'pilot_root': str(pilot), 'yaw_mapping_source_index': source_index.tolist(), 'jobs': rows,
        'legacy_comparison': 'Same physical normals; exact retained legacy function. Counterfactual, not a rerun of historical data.',
        'connectivity_limit': 'Four-neighbour XY diagnostic is not a curvature-constrained vehicle reachability proof.'}
    (output/'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    for row in rows:
        print(row['name'], json.dumps({key: row[key] for key in ('layers', 'all_yaw_free_xy_connectivity', 'endpoint_states_all_free')}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot_root', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.pilot_root.resolve(), args.output_dir.resolve())


if __name__ == '__main__':
    main()
