"""Test saved sim_dataset train height fields without changing planner settings."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import shutil
import signal
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import yaml

from geometry.scout_generation import CONTRACT
from simulation.run_scout_real_generation_pilot import (
    execute, save, handle_termination, GENERATION_LAUNCH, UNUSED_VAL,
)


DATA = Path(__file__).resolve().parents[1]/'data/sim_dataset/train'
REFERENCE = Path(__file__).resolve().parent/'diagnostics/scout_restored_generation_20261020_v2'


def heightfield_crop(metadata):
    """Central metric 20m crop, no XY/Z scaling or extra terrain smoothing."""
    tensor = np.asarray(metadata['tensor'])
    z = np.asarray(tensor[..., 0], dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError('Source height field is incomplete; no missing-cell fill in this pilot')
    xmin, xmax, ymin, ymax = metadata['bounds']
    resolution = float(metadata['resolution'])
    if not (np.isclose(xmax-xmin, z.shape[1]*resolution)
            and np.isclose(ymax-ymin, z.shape[0]*resolution)):
        raise ValueError('Saved bounds/resolution do not describe the height grid')
    source_y = ymin+(np.arange(z.shape[0])+.5)*resolution
    source_x = xmin+(np.arange(z.shape[1])+.5)*resolution
    interpolate = RegularGridInterpolator((source_y, source_x), z, bounds_error=True)
    axis = -10.+(np.arange(100)+.5)*.2
    xx, yy = np.meshgrid(axis, axis)
    elevation = interpolate(np.stack([yy, xx], -1)).astype(np.float32)
    gy, gx = np.gradient(elevation.astype(np.float64), .2)
    normal = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    # Same 5cm surface sampling used by the canonical map pipeline. The cloud
    # represents ONLY the saved height field; missing raw obstacles stay unknown.
    dense_axis = -10.+(np.arange(400)+.5)*.05
    dx, dy = np.meshgrid(dense_axis, dense_axis)
    grid_interpolate = RegularGridInterpolator((axis, axis), elevation,
                                              bounds_error=False, fill_value=None)
    # Clamp the thin outer strip, matching the canonical surface's nearest edge.
    query = np.stack([np.clip(dy, axis[0], axis[-1]), np.clip(dx, axis[0], axis[-1])], -1)
    dense_z = grid_interpolate(query)
    points = np.stack([dx, dy, dense_z], -1).reshape(-1, 3).astype('<f4')
    native_z = interpolate(np.stack([dy, dx], -1))
    conversion = {
        'source_bounds': list(metadata['bounds']), 'source_resolution_m': resolution,
        'crop_bounds': [-10., 10., -10., 10.], 'target_resolution_m': .2,
        'xy_scale': 1., 'z_scale': 1., 'height_interpolation': 'bilinear',
        'normal_semantics': 'upward_height_gradient_not_ambiguous_legacy_normal_channels',
        'known_surface_semantics': 'finite_saved_height_field_not_sensor_observation',
        'collision_cloud_semantics': 'reconstructed_height_surface_only_no_raw_obstacle_returns',
        'max_dense_height_difference_from_native_bilinear_m': float(np.max(abs(dense_z-native_z))),
    }
    return elevation, normal.astype(np.float32), points, conversion


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    reference = json.loads((REFERENCE/'plan.json').read_text())
    if reference['scope']['generation_contract'] != CONTRACT:
        raise ValueError('Current physical contract changed since the restored-parameter pilot')
    profile = output/'planner_params.yaml'
    shutil.copy2(REFERENCE/'planner_params.yaml', profile)
    scope = dict(reference['scope'])
    scope.update(evidence_label='sim_dataset_train_heightfield_generation_diagnostic_not_validation',
                 selection='First two distinct complete train height fields in sorted environment order, frozen before planning',
                 domains=['sim_dataset'], maps=2,
                 planner_profile_snapshot=str(profile),
                 planner_parameters=yaml.safe_load(profile.read_text()),
                 map_conversion='fixed central 20m metric crop from saved 40m height grid',
                 original_obstacle_cloud_available=False,
                 created_utc=datetime.now(timezone.utc).isoformat())
    jobs, seen = [], []
    for source in sorted(DATA.glob('env*/map.p')):
        with source.open('rb') as handle:
            metadata = pickle.load(handle)
        height = np.asarray(metadata['tensor'])[..., 0]
        if not np.isfinite(height).all() or any(np.array_equal(height, z) for z in seen):
            continue
        elevation, normal, points, conversion = heightfield_crop(metadata)
        seen.append(height.copy())
        name = 'sim_'+source.parent.name
        directory = output/name
        inputs = directory/'inputs'
        inputs.mkdir(parents=True)
        shutil.copy2(source, inputs/'source_map.p')
        cloud = inputs/'map.pcd'
        header = ('VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
                  f'WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n')
        cloud.write_bytes(header.encode('ascii')+points.tobytes())
        known = np.ones(elevation.shape, bool)
        np.savez_compressed(cloud.with_suffix('.npz'), elevation=elevation,
                            normal_x=normal[..., 0], normal_y=normal[..., 1], normal_z=normal[..., 2],
                            valid_mask=known, observed_mask=known, resolution=.2, size=20.)
        index = int(source.parent.name[3:])
        provenance = dict(canonical_map=True, domain='sim_dataset', site_id='sim_dataset_train',
                          split='train', canonical_map_index=index, source_file=str(source),
                          conversion=conversion)
        save(cloud.with_suffix('.json'), provenance)
        values = {
            'generation_contract': CONTRACT['id'], 'planner_params': profile,
            'num_environments': 1, 'train_paths_per_env': 1, 'val_paths_per_env': 0,
            'stop_after_train': 'true', 'terminate_after_generator': 'true',
            'start_env_id': index, 'dataset_dir': directory/'dataset',
            'external_map_path': cloud, 'external_map_paths': cloud,
            'train_external_map_paths': cloud, 'val_external_map_paths': UNUSED_VAL,
            'external_map_is_canonical': 'true', 'canonical_primary_scene_count': 1,
            'canonical_pool_start_env_id': index, 'external_domain': 'sim_dataset',
            'train_external_site_id': 'sim_dataset_train', 'val_external_site_id': 'unused_synthetic_placeholder',
            'external_map_fixed_yaw_deg': 0, 'map_pcd': cloud,
            'generation_random_seed': scope['seed'],
            'medium_distance_fraction': 1., 'long_distance_fraction': 0.,
            'moderate_complexity_fraction': 0., 'high_complexity_fraction': 0.,
            'max_path_retries_before_regenerate': scope['failed_attempt_limit_per_map'],
            'mark_unplannable_canonical': 'true', 'enable_rviz': 'false',
        }
        launch = directory/'generate.launch'
        args = '\n'.join(f'    <arg name={quoteattr(key)} value={quoteattr(str(value))}/>'
                         for key, value in values.items())
        launch.write_text(f'<launch>\n  <include file={quoteattr(str(GENERATION_LAUNCH))}>\n{args}\n  </include>\n</launch>\n')
        jobs.append(dict(name=name, domain='sim_dataset', source=str(source), source_site='sim_dataset_train',
                         environment_id=index, directory=str(directory), launch=str(launch),
                         ros_port=11840+len(jobs), conversion=conversion))
        if len(jobs) == scope['maps']:
            break
    if len(jobs) != scope['maps']:
        raise ValueError('Fewer than two distinct complete training height fields')
    save(output/'plan.json', {'scope': scope, 'jobs': jobs})
    return scope, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, handle_termination)
    output = args.output_dir.resolve()
    scope, jobs = prepare(output)
    execute(output, scope, jobs)


if __name__ == '__main__':
    main()
