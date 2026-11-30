"""Bounded smoke test of the restored generator on the same two raw-map crops."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import shutil
import signal
import socket
import xml.etree.ElementTree as ET

import numpy as np

from simulation.run_scout_real_generation_pilot import execute, handle_termination, save


ROOT = Path('/home/sdu/uneven_planner')
REFERENCE = Path(__file__).resolve().parent/'diagnostics/scout_sim_raw_generation_20261020_v2'
LAUNCH = ROOT/'src/uneven_planner/plan_manager/launch/terrain_dataset_generation.launch'
PARAMS = ROOT/'src/uneven_planner/plan_manager/params/data_generation_fixed.yaml'


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    previous = json.loads((REFERENCE/'plan.json').read_text())
    assert len(previous['jobs']) == 2
    profile = output/'planner_params.yaml'
    shutil.copy2(PARAMS, profile)
    frozen_launch = output/'terrain_dataset_generation.launch'
    content = LAUNCH.read_text()
    parameter_file = '$(find plan_manager)/params/data_generation_fixed.yaml'
    assert content.count(parameter_file) == 2
    frozen_launch.write_text(content.replace(parameter_file, str(profile)))
    scope = {
        'evidence_label': 'hab_only_two_simulator_raw_train_crops_functional_test_not_validation',
        'selection': 'Same two previously frozen simulator raw crops; no map reselection',
        'implementation': 'restored_old_generator_only_h_a_b_changed',
        'geometry_m': {'h': 0.22624381082183254, 'a': .249, 'b': .29153},
        'seed': previous['scope']['seed'], 'maps': 2, 'paths_per_map': 1,
        'failed_attempt_limit_per_map': 10, 'wall_seconds_per_map': 240,
        'gpu_used': False, 'cpu_jobs_at_once': 1, 'omp_threads': 2,
        'validation_access': False, 'protected_final_access': False,
        'same_inputs_as': str(REFERENCE),
        'comparison_boundary': 'Same PCD/NPZ and seed, not forced identical requests: occupancy changes pose prefilter.',
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    jobs = []
    for index, old in enumerate(previous['jobs']):
        directory = output/old['name']
        inputs = directory/'inputs'
        inputs.mkdir(parents=True)
        for suffix in ('.pcd', '.npz', '.json'):
            source = Path(old['directory'])/'inputs'/('map'+suffix)
            destination = inputs/('map'+suffix)
            shutil.copy2(source, destination)
            if suffix != '.json':
                assert source.read_bytes() == destination.read_bytes()
        metadata = json.loads((inputs/'map.json').read_text())
        assert metadata['split'] == 'train'
        # Clear only this private copy's old return flags so it is actually tested.
        metadata.pop('needs_return', None)
        metadata.pop('needs_return_reason', None)
        save(inputs/'map.json', metadata)
        tree = ET.parse(old['launch'])
        include = tree.getroot().find('include')
        include.set('file', str(frozen_launch))
        for argument in list(include):
            name = argument.get('name')
            if name in ('generation_contract', 'planner_params'):
                include.remove(argument)
            elif name == 'dataset_dir':
                argument.set('value', str(directory/'dataset'))
            elif name in ('external_map_path', 'external_map_paths',
                          'train_external_map_paths', 'map_pcd'):
                argument.set('value', str(inputs/'map.pcd'))
        launch = directory/'generate.launch'
        tree.write(launch, encoding='unicode')
        port = 11846+index
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
        jobs.append(dict(name=old['name'], directory=str(directory), launch=str(launch),
                         ros_port=port, environment_id=old['environment_id'],
                         source_site=old['source_site'], crop=old['crop']))
    save(output/'plan.json', {'scope': scope, 'jobs': jobs})
    return scope, jobs


def analyze(output, scope, jobs):
    state = json.loads((output/'state.json').read_text())
    rows = []
    for job, runtime in zip(jobs, state['results']):
        dataset = Path(job['directory'])/'dataset'
        manifest_file = dataset/'experiment_manifest.json'
        manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
        paths = sorted((dataset/'train').glob('env*/path_*.p'))
        path_checks = []
        for path in paths:
            with path.open('rb') as stream:
                data = pickle.load(stream)
            states = np.asarray(data['path'])
            path_checks.append({'path': str(path), 'shape': list(states.shape),
                                'all_finite': bool(np.isfinite(states).all()),
                                'planner_map_version': data.get('planner_map_version')})
        rows.append(dict(name=job['name'], runtime=runtime,
            manifest_status=manifest.get('status'),
            attempts=len(manifest.get('attempts', [])),
            outcomes=dict(Counter(a['outcome'] for a in manifest.get('attempts', []))),
            retry_statistics=manifest.get('retry_statistics', {}), paths=path_checks))
    totals = Counter()
    for row in rows:
        totals.update(row['outcomes'])
    result = dict(scope=scope, jobs=rows,
                  paths_saved=sum(r['runtime']['paths_saved'] for r in rows),
                  target_paths=len(jobs), total_attempts=sum(r['attempts'] for r in rows),
                  outcomes=dict(totals),
                  wall_seconds_including_startup_cleanup=sum(r['runtime']['wall_seconds'] for r in rows))
    save(output/'analysis.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('scope', 'jobs')},
                     indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    signal.signal(signal.SIGTERM, handle_termination)
    scope, jobs = prepare(output)
    execute(output, scope, jobs)
    analyze(output, scope, jobs)


if __name__ == '__main__':
    main()
