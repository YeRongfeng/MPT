"""Four fixed training crops, one path each; bounded CPU generation pilot.

Run after sourcing uneven_planner/devel/setup.bash. Sources and web review
metadata are copied before generation because its return-marker logic writes
the canonical JSON sidecar. Never use validation/final crops in this pilot.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from xml.sax.saxutils import quoteattr

import yaml

from geometry.scout_generation import CONTRACT


WORKSPACE = Path('/home/sdu/uneven_planner')
GENERATION_LAUNCH = WORKSPACE/'src/uneven_planner/plan_manager/launch/terrain_dataset_generation.launch'
PROFILE = WORKSPACE/'src/uneven_planner/plan_manager/params/scout_data_generation.yaml'
UNUSED_VAL = Path(__file__).resolve().parent/'diagnostics/scout_generation_integration_20261019/synthetic_v8/unused_synthetic_val.pcd'


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    frozen_profile = output/'planner_params.yaml'
    shutil.copy2(PROFILE, frozen_profile)
    scope = {'evidence_label': 'real_train_crop_generation_functional_pilot_not_validation',
             'selection': 'First two manifest train crops per domain whose existing quality label is pass; frozen before planning.',
             'domains': ['desert', 'forest'], 'maps': 4, 'paths_per_map': 1,
             'failed_attempt_limit_per_map': 10, 'wall_seconds_per_map': 240,
             'cpu_jobs_at_once': 1, 'omp_threads': 2, 'gpu_used': False,
             'seed': 20261019, 'distance_profile': 'medium', 'heading_profile': 'simple',
             'generation_contract': dict(CONTRACT), 'protected_final_access': False,
             'planner_profile_snapshot': str(frozen_profile),
             'planner_parameters': yaml.safe_load(frozen_profile.read_text()),
             'validation_access': False, 'full_dataset_ready': False,
             'created_utc': datetime.now(timezone.utc).isoformat()}
    jobs = []
    for domain in scope['domains']:
        manifest_path = WORKSPACE/f'dataset/canonical/{domain}/reviewed_regions/approved_canonical_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        qualified = []
        for name in manifest['train_maps']:
            source = Path(name)
            metadata = json.loads(source.with_suffix('.json').read_text())
            if metadata.get('split') != 'train':
                raise ValueError(f'Train pool contains a non-training crop: {source}')
            if (metadata.get('quality') or {}).get('quality') == 'pass':
                qualified.append((source, metadata))
        if len(qualified) < 2:
            raise ValueError(f'{domain}: fewer than two existing quality-passed train crops')
        for source, metadata in qualified[:2]:
            name = f'{domain}_{source.stem}'
            directory = output/name
            inputs = directory/'inputs'
            inputs.mkdir(parents=True)
            for suffix in ('.pcd', '.npz', '.json'):
                shutil.copy2(source.with_suffix(suffix), inputs/('map'+suffix))
            copied = inputs/'map.pcd'
            env_id = int(metadata['canonical_map_index'])
            values = {
                'generation_contract': CONTRACT['id'], 'planner_params': frozen_profile,
                'num_environments': 1, 'train_paths_per_env': 1, 'val_paths_per_env': 0,
                'stop_after_train': 'true', 'terminate_after_generator': 'true',
                'start_env_id': env_id, 'dataset_dir': directory/'dataset',
                'external_map_path': copied, 'external_map_paths': copied,
                'train_external_map_paths': copied, 'val_external_map_paths': UNUSED_VAL,
                'external_map_is_canonical': 'true', 'canonical_primary_scene_count': 1,
                'canonical_pool_start_env_id': env_id, 'external_domain': domain,
                'train_external_site_id': metadata['site_id'], 'val_external_site_id': 'unused_synthetic_placeholder',
                'external_map_fixed_yaw_deg': 0, 'map_pcd': copied,
                'generation_random_seed': scope['seed'],
                'medium_distance_fraction': 1., 'long_distance_fraction': 0.,
                'moderate_complexity_fraction': 0., 'high_complexity_fraction': 0.,
                'max_path_retries_before_regenerate': 10, 'mark_unplannable_canonical': 'true',
                'enable_rviz': 'false',
            }
            launch = directory/'generate.launch'
            args = '\n'.join(f'    <arg name={quoteattr(key)} value={quoteattr(str(value))}/>'
                             for key, value in values.items())
            launch.write_text(f'<launch>\n  <include file={quoteattr(str(GENERATION_LAUNCH))}>\n{args}\n  </include>\n</launch>\n')
            jobs.append({'name': name, 'domain': domain, 'source': str(source),
                         'source_metadata': str(source.with_suffix('.json')), 'source_site': metadata['site_id'],
                         'source_quality': metadata['quality'], 'observed_fraction': metadata.get('observed_fraction'),
                         'environment_id': env_id, 'directory': str(directory), 'launch': str(launch),
                         'ros_port': 11840+len(jobs)})
    save(output/'plan.json', {'scope': scope, 'jobs': jobs})
    return scope, jobs


def stop_owned(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run(output):
    scope, jobs = prepare(output)
    execute(output, scope, jobs)


def execute(output, scope, jobs):
    """Run already frozen pilot inputs with the same bounded ROS lifecycle."""
    state = {'status': 'running', 'supervisor_pid': os.getpid(), 'results': []}
    save(output/'state.json', state)
    for job in jobs:
        directory = Path(job['directory'])
        env = dict(os.environ, ROS_MASTER_URI=f"http://127.0.0.1:{job['ros_port']}", ROS_IP='127.0.0.1',
                   ROS_HOME=str(directory/'ros_home'), ROS_LOG_DIR=str(directory/'ros_logs'),
                   MPLCONFIGDIR=str(output/'mpl_cache'), CUDA_VISIBLE_DEVICES='',
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1',
                   PYTHONDONTWRITEBYTECODE='1')
        state['current_job'] = job['name']
        started = time.monotonic()
        timeout = False
        with (directory/'generation.log').open('w') as log:
            process = subprocess.Popen(['roslaunch', '-p', str(job['ros_port']), job['launch']],
                                       env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state['current_launch_pid'] = process.pid
            save(output/'state.json', state)
            print('Started', job['name'], 'PID', process.pid, flush=True)
            try:
                process.wait(timeout=scope['wall_seconds_per_map'])
            except subprocess.TimeoutExpired:
                timeout = True
            finally:
                stop_owned(process)
        result = {'name': job['name'], 'returncode': process.returncode, 'wall_timeout': timeout,
                  'wall_seconds': time.monotonic()-started,
                  'paths_saved': len(list((directory/'dataset/train').glob('env*/path_*.p')))}
        state['results'].append(result)
        save(output/'state.json', state)
        print('Finished', json.dumps(result), flush=True)
    state['status'] = 'completed'
    state.pop('current_job', None)
    state.pop('current_launch_pid', None)
    save(output/'state.json', state)


def handle_termination(*_):
    raise SystemExit('Supervisor terminated')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if not UNUSED_VAL.is_file():
        parser.error('Missing unused synthetic split placeholder; no real validation source will be substituted')
    signal.signal(signal.SIGTERM, handle_termination)
    run(args.output_dir.resolve())


if __name__ == '__main__':
    main()
