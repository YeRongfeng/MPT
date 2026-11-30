"""Associate endpoint-screened fixed requests with yaw initializations and ALM residuals."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def analyze(directory, control):
    requests = []
    for name in ('sim_raw_crop_000', 'sim_raw_crop_001'):
        folder = directory/name
        records = [json.loads(line) for line in (folder/'optimizer_trace.jsonl').read_text().splitlines()]
        errors = [r for r in records if 'error' in r['kind']]
        assert not errors, errors
        candidates = [json.loads(line) for line in (folder/'endpoint_checks.jsonl').read_text().splitlines()]
        accepted = [r for r in candidates if r['pair_feasible']]
        attempts = read(folder/'dataset/experiment_manifest.json')['attempts']
        paths = {r['solve']:r for r in records if r['kind'] == 'initial_path'}
        final = {r['solve']:r for r in records if r['kind'] == 'outer_residual'}
        assert len(accepted) == len(attempts) == len(paths) == len(final)
        if control:
            reference = control/name
            old = read(reference/'dataset/experiment_manifest.json')['attempts']
            assert [(a['start_pose'],a['target_pose'],a['outcome']) for a in attempts] == [
                (a['start_pose'],a['target_pose'],a['outcome']) for a in old]
            # The debugger must not alter the optimizer's numerical sequence.
            pattern = r'reshx: ([^\n]+)'
            assert re.findall(pattern,(folder/'generation.log').read_text()) == re.findall(
                pattern,(reference/'generation.log').read_text())
        for solve, (candidate, attempt) in enumerate(zip(accepted, attempts),1):
            last, path = final[solve], paths[solve]
            assert (not last['passes_original_rule']) == (attempt['outcome'] == 'planning_failed')
            components = {'nonholonomic':last['nonholonomic']['scaled_max_abs']}
            components.update({k:v['scaled_stop_error'] for k,v in last['constraints'].items()})
            requests.append({'map':name, 'candidate_request':candidate['candidate_request'],
                'solve':solve, 'outcome':attempt['outcome'],
                'max_yaw_jump':path['max_yaw_jump'], 'final_yaw_jump':path['final_yaw_jump'],
                'initial_last_two_poses':path['poses'][-2:],
                'dominant_scaled_stop_component':max(components,key=components.get),
                'scaled_stop_error':last['scaled_stop_error'],
                'last_constraints':last['constraints'], 'last_nonholonomic':last['nonholonomic']})
    result = {'actual_planning_requests':len(requests),
              'saved':sum(r['outcome']=='saved' for r in requests),
              'optimizer_failures':sum(r['outcome']=='planning_failed' for r in requests),
              'failed_dominant_components':dict(Counter(r['dominant_scaled_stop_component']
                   for r in requests if r['outcome']=='planning_failed')),
              'requests':requests}
    (directory/'field_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    for r in requests:
        print(r['map'],r['candidate_request'],r['outcome'],
              'final_yaw_jump=',round(r['final_yaw_jump'],6),
              'stop=',r['dominant_scaled_stop_component'],r['scaled_stop_error'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--control',type=Path)
    args = parser.parse_args()
    analyze(args.directory,args.control)
