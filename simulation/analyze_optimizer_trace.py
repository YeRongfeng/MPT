"""Summarize read-only ALM traces and the one-variable stopping-precision probe."""
from collections import Counter, defaultdict
import importlib.util
import json
import math
from pathlib import Path
import re

import yaml


BASE = Path(__file__).resolve().parent/'diagnostics'
TRACE = BASE/'scout_optimizer_trace_20261020_v2'
CONTROL = BASE/'scout_overlap_fix_20261020/treatment'
PROBE = BASE/'scout_optimizer_delta_probe_20261020'


def read(path):
    return json.loads(path.read_text())


def main():
    groups = []
    dominant = Counter()
    stops = Counter()
    endpoint_infeasible = []
    for name in ('sim_raw_crop_000', 'sim_raw_crop_001'):
        directory = TRACE/name
        rows = [json.loads(line) for line in (directory/'optimizer_trace.jsonl').read_text().splitlines()]
        assert not [r for r in rows if 'error' in r['kind']], 'Trace contained errors'
        requests = read(directory/'requests.json')
        manifest = read(directory/'dataset/experiment_manifest.json')
        control = read(CONTROL/name/'dataset/experiment_manifest.json')
        assert [r['outcome'] for r in manifest['attempts']] == [r['outcome'] for r in control['attempts']]
        for file in ('inputs/map.pcd', 'inputs/map.npz', 'requests.json', 'replay_generator.py'):
            assert (directory/file).read_bytes() == (CONTROL/name/file).read_bytes()
        pattern = r'reshx: ([^\n]+)'
        assert re.findall(pattern, (directory/'generation.log').read_text()) == re.findall(
            pattern, (CONTROL/name/'generation.log').read_text()), 'Numerical residual sequence changed'

        # Optimized debug lines can stop twice on a successful branch. Associate
        # snapshots with the preceding real L-BFGS return, not source hit counts.
        inner_index = defaultdict(int)
        snapshots = {}
        for record in rows:
            solve = record['solve']
            if record['kind'] == 'inner_stop':
                inner_index[solve] += 1
                stops[record['return_code']] += 1
            elif record['kind'] == 'outer_residual':
                key = (solve, inner_index[solve])
                assert key[1] > 0
                if key in snapshots:
                    old = dict(snapshots[key]); new = dict(record)
                    old.pop('outer'); new.pop('outer')
                    assert old == new, 'Different snapshots associated with one inner solve'
                else:
                    snapshots[key] = record
        for i, request in enumerate(requests, 1):
            iterations = [snapshots[key] for key in sorted(snapshots) if key[0] == i]
            assert len(iterations) == inner_index[i]
            first, last = iterations[0], iterations[-1]
            failed = not last['passes_original_rule']
            assert failed == (manifest['attempts'][i-1]['outcome'] == 'planning_failed')
            errors = {'nonholonomic':last['nonholonomic']['scaled_max_abs']}
            errors.update({key: value['scaled_stop_error'] for key,value in last['constraints'].items()})
            cause = max(errors, key=errors.get)
            if failed:
                dominant[cause] += 1
            for kind, value in last['constraints'].items():
                pose = value['worst_pose']
                if not failed or value['raw_max_signed'] <= 0 or pose['sample'] not in (0,last['samples']-1):
                    continue
                endpoint = 'start' if pose['sample'] == 0 else 'goal'
                target = request['start_pose'] if endpoint == 'start' else request['target_pose']
                assert math.dist(pose['xy'],target[:2]) < 1e-8
                assert abs(math.atan2(math.sin(pose['yaw']-target[2]),math.cos(pose['yaw']-target[2]))) < 1e-8
                endpoint_infeasible.append({'map':name, 'request':i, 'endpoint':endpoint,
                    'constraint':kind, 'raw_signed_violation':value['raw_max_signed'],
                    'scaled_primal_violation':value['scaled_max_positive']})
            groups.append({'map':name, 'request':i, 'failed':failed,
                           'outer_iterations':len(iterations),
                           'dominant_current_stop_component':cause,
                           'first_scaled_error':first['scaled_stop_error'],
                           'last_scaled_error':last['scaled_stop_error'],
                           'last_nonholonomic':last['nonholonomic'],
                           'last_constraints':last['constraints']})
    assert len(groups) == 15 and sum(g['failed'] for g in groups) == 12
    assert sum(stops.values()) == 135
    config = yaml.safe_load((CONTROL/'planner_params.yaml').read_text())
    candidate = yaml.safe_load((PROBE/'planner_params.yaml').read_text())
    candidate['alm_traj_opt']['delta'] = config['alm_traj_opt']['delta']
    assert config == candidate, 'Probe changed more than delta'
    spec = importlib.util.spec_from_file_location('verify', Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/verify_public_20m_dataset.py'))
    verifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(verifier)
    errors = []
    for name, count in (('sim_raw_crop_000',2),('sim_raw_crop_001',1)):
        assert (CONTROL/name/'requests.json').read_bytes() == (PROBE/name/'requests.json').read_bytes()
        assert [r['outcome'] for r in read(CONTROL/name/'dataset/experiment_manifest.json')['attempts']] == [r['outcome'] for r in read(PROBE/name/'dataset/experiment_manifest.json')['attempts']]
        verifier.verify_split(PROBE/name/'dataset','train',1,count,
                              'simulator_raw_train_development',errors)
    assert not errors, errors
    result = {'fixed_requests':15,'optimizer_failures':12,'saved':3,
              'dominant_scaled_stop_components':dict(dominant),
              'inner_return_codes':dict(stops),
              'fixed_endpoint_infeasible_lower_bound':endpoint_infeasible,
              'delta_probe':{'production_delta':1e-4,'candidate_delta':1e-6,
                  'saved_before':3,'saved_after':3,'request_outcomes_identical':True,
                  'production_changed':False,
                  'control_wall_seconds':sum(r['wall_seconds'] for r in read(CONTROL/'state.json')['results']),
                  'probe_wall_seconds':sum(r['wall_seconds'] for r in read(PROBE/'state.json')['results'])},
              'requests':groups}
    (TRACE/'analysis_detailed.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='requests'},indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
