"""Two raw simulator crops via the existing canonical exporter, not saved grids."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import signal
import sys
from types import SimpleNamespace
from xml.sax.saxutils import quoteattr

import numpy as np
import yaml

from geometry.scout_generation import CONTRACT
from simulation.run_scout_real_generation_pilot import (
    execute, save, handle_termination, GENERATION_LAUNCH, UNUSED_VAL,
)


SOURCE = Path('/home/sdu/yrf/src/sim_environment_arranger/pcd/map_my.pcd')
REFERENCE = Path(__file__).resolve().parent/'diagnostics/scout_restored_generation_20261020_v2'


def crop_raw(points, rng):
    """Same metric rotation/crop construction as sample_rotated_external_crop."""
    lo, hi = points[:, :2].min(0), points[:, :2].max(0)
    yaw = float(rng.uniform(-np.pi, np.pi))
    c, s = np.cos(yaw), np.sin(yaw)
    extent = 11.*(abs(c)+abs(s))  # 20m crop plus existing 1m normal-fit padding.
    center = rng.uniform(lo+extent, hi-extent)
    local = points.copy()
    delta = points[:, :2]-center
    local[:, 0] = c*delta[:, 0]+s*delta[:, 1]
    local[:, 1] = -s*delta[:, 0]+c*delta[:, 1]
    exact = local[(np.abs(local[:, :2]) < 10.).all(1)]
    padded = local[(np.abs(local[:, :2]) < 11.).all(1)]
    return exact, padded, {'center_in_raw_source_frame': center.tolist(),
                           'yaw_rad': yaw, 'yaw_deg': float(np.degrees(yaw)),
                           'target_size_m': 20., 'normal_fit_padding_m': 1.,
                           'xy_scale': 1., 'z_scale': 1.,
                           'crop_points': len(exact), 'padded_points': len(padded)}


def write_cloud(path, points):
    points = np.asarray(points, dtype='<f4')
    header = ('VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n')
    path.write_bytes(header.encode('ascii')+points.tobytes())


def prepare(output):
    import open3d as o3d
    scripts = GENERATION_LAUNCH.parent.parent/'scripts'
    sys.path.insert(0, str(scripts))
    from build_approved_canonical_maps import processing_args
    from sample_laz_mother_map import build_surface, save_npz

    output.mkdir(parents=True, exist_ok=False)
    reference = json.loads((REFERENCE/'plan.json').read_text())
    if reference['scope']['generation_contract'] != CONTRACT:
        raise ValueError('Physical/planning contract changed since parameter restoration')
    profile = output/'planner_params.yaml'
    shutil.copy2(REFERENCE/'planner_params.yaml', profile)
    shutil.copy2(SOURCE, output/'source_map_my.pcd')
    points = np.asarray(o3d.io.read_point_cloud(str(output/'source_map_my.pcd')).points)
    if not np.isfinite(points).all():
        raise ValueError('Simulator source has non-finite XYZ')
    scope = dict(reference['scope'])
    scope.update(evidence_label='simulator_raw_pcd_train_development_generation_pilot_not_validation',
                 selection='Two sequential fixed-seed random raw 20m crops; no selection by planning outcome',
                 domains=['simulator_raw'], maps=2,
                 planner_profile_snapshot=str(profile),
                 planner_parameters=yaml.safe_load(profile.read_text()),
                 source_cloud=str(SOURCE), source_points=len(points),
                 source_bounds=[points.min(0).tolist(), points.max(0).tolist()],
                 crop_seed=20261019, original_obstacle_cloud_available=True,
                 created_utc=datetime.now(timezone.utc).isoformat())
    # Use the UNMODIFIED existing canonical exporter recipe, as used by the
    # forest/desert input maps in the preceding pilot. Do not invent a new
    # missing-cell fill or silently use the legacy converter's NaN grid.
    cli = SimpleNamespace(domain='simulator_raw', size=20., resolution=.2,
        fit_radius=.9, surface_cell_size=1., ground_band_below=.25,
        ground_band_above=.35, envelope_outlier=.75, direct_fit_min_points=5,
        planner_surface_resolution=.05, raw_below_surface_tolerance=1.,
        raw_above_surface_tolerance=50., coverage_resolution=1.,
        yrf_coarse_resolution=.2, yrf_voxel_size=.1,
        yrf_lower_envelope_filter_size=7)
    fitting = processing_args(SOURCE, cli, 'simulator_raw_train_development', 'als')
    scope['map_processing_parameters'] = vars(fitting)
    rng = np.random.default_rng(scope['crop_seed'])
    jobs = []
    for index in range(scope['maps']):
        exact, padded, crop = crop_raw(points, rng)
        directory = output/f'sim_raw_crop_{index:03d}'
        inputs = directory/'inputs'
        inputs.mkdir(parents=True)
        write_cloud(inputs/'raw_crop.pcd', exact)
        write_cloud(inputs/'normal_fit_padding.pcd', padded)
        jobs.append(dict(name=directory.name, domain='simulator_raw', source=str(SOURCE),
                         source_site='simulator_raw_train_development', environment_id=index,
                         directory=str(directory), launch=str(directory/'generate.launch'),
                         ros_port=11840+index, crop=crop))
    # Freeze selection before map conversion and before any planning.
    save(output/'plan.json', {'scope': scope, 'jobs': jobs})
    for job in jobs:
        inputs = Path(job['directory'])/'inputs'
        exact = np.asarray(o3d.io.read_point_cloud(str(inputs/'raw_crop.pcd')).points)
        padded = np.asarray(o3d.io.read_point_cloud(str(inputs/'normal_fit_padding.pcd')).points)
        surface = build_surface(exact, padded, fitting)
        if not surface['valid'].all():
            raise ValueError('Existing canonical exporter returned an incomplete crop')
        save_npz(inputs/'map.npz', surface, fitting,
                 np.asarray(job['crop']['center_in_raw_source_frame']), job['crop']['yaw_rad'])
        write_cloud(inputs/'map.pcd', surface['planner_xyz'])
        save(inputs/'map.json', dict(canonical_map=True, split='train', domain=job['domain'],
            site_id=job['source_site'], canonical_map_index=job['environment_id'],
            source_file=str(SOURCE), crop=job['crop'],
            observed_fraction=float(surface['observed'].mean()),
            vertical_origin_m=float(surface['vertical_origin']),
            source_raw_points=len(exact), retained_raw_points=len(surface['raw_xyz']),
            surface_semantics='unmodified_web_canonical_exporter_sim_elevation',
            processing_parameters=vars(fitting),
            collision_cloud_semantics='existing_dense_fitted_surface_plus_supported_original_raw_returns'))
        print('Prepared', job['name'], 'raw points', len(exact),
              'retained', len(surface['raw_xyz']), 'observed', float(surface['observed'].mean()), flush=True)
    for job in jobs:
        directory = Path(job['directory'])
        cloud = directory/'inputs/map.pcd'
        index = job['environment_id']
        values = {
            'generation_contract': CONTRACT['id'], 'planner_params': profile,
            'num_environments': 1, 'train_paths_per_env': 1, 'val_paths_per_env': 0,
            'stop_after_train': 'true', 'terminate_after_generator': 'true',
            'start_env_id': index, 'dataset_dir': directory/'dataset',
            'external_map_path': cloud, 'external_map_paths': cloud,
            'train_external_map_paths': cloud, 'val_external_map_paths': UNUSED_VAL,
            'external_map_is_canonical': 'true', 'canonical_primary_scene_count': 1,
            'canonical_pool_start_env_id': index, 'external_domain': job['domain'],
            'train_external_site_id': job['source_site'], 'val_external_site_id': 'unused_synthetic_placeholder',
            'external_map_fixed_yaw_deg': 0, 'map_pcd': cloud,
            'generation_random_seed': scope['seed'],
            'medium_distance_fraction': 1., 'long_distance_fraction': 0.,
            'moderate_complexity_fraction': 0., 'high_complexity_fraction': 0.,
            'max_path_retries_before_regenerate': 10, 'mark_unplannable_canonical': 'true',
            'enable_rviz': 'false',
        }
        args = '\n'.join(f'    <arg name={quoteattr(k)} value={quoteattr(str(v))}/>' for k, v in values.items())
        Path(job['launch']).write_text(f'<launch>\n  <include file={quoteattr(str(GENERATION_LAUNCH))}>\n{args}\n  </include>\n</launch>\n')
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
