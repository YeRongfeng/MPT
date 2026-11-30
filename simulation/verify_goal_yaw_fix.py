"""Verify the single initialization change against the fixed-candidate control."""
import importlib.util
import json
import math
from pathlib import Path
import re

from simulation.analyze_endpoint_field_trace import analyze, read


BASE = Path(__file__).resolve().parent/'diagnostics'
ROOT = BASE/'scout_goal_yaw_fix_20261020'
CONTROL = BASE/'scout_endpoint_field_trace_20261020_v2'
TREATMENT = ROOT/'treatment'
PLANNER = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager')


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    analyze(TREATMENT,None)
    before = (ROOT/'before/only_planner.cpp').read_text()
    after = (PLANNER/'src/only_planner.cpp').read_text()
    statement = 'init_path.push_back(end_state);'
    assert before.count(statement) == after.count(statement) == 1
    def without_move_and_comments(source):
        source = re.sub(r'//[^\n]*','',source).replace(statement,'')
        return '\n'.join(line.strip() for line in source.splitlines() if line.strip())
    assert without_move_and_comments(before) == without_move_and_comments(after)
    assert after.index(statement) < after.index('double dyaw;')
    assert before.index(statement) > before.index('double dyaw;')
    parameters = (CONTROL/'planner_params.yaml').read_bytes()
    assert (TREATMENT/'planner_params.yaml').read_bytes() == parameters
    assert (PLANNER/'params/data_generation_fixed.yaml').read_bytes() == parameters
    spec = importlib.util.spec_from_file_location('legacy_verifier',PLANNER/'scripts/verify_public_20m_dataset.py')
    verifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(verifier)
    results = []
    for name in ('sim_raw_crop_000','sim_raw_crop_001'):
        old, new = CONTROL/name,TREATMENT/name
        for file in ('inputs/map.pcd','inputs/map.npz','candidate_requests.json'):
            assert (old/file).read_bytes() == (new/file).read_bytes()
        old_checks,new_checks = records(old/'endpoint_checks.jsonl'),records(new/'endpoint_checks.jsonl')
        assert len(old_checks) == len(new_checks)
        for a,b in zip(old_checks,new_checks):
            a.pop('seconds'); b.pop('seconds')
            assert a == b
        old_attempts = read(old/'dataset/experiment_manifest.json')['attempts']
        new_manifest = read(new/'dataset/experiment_manifest.json')
        new_attempts = new_manifest['attempts']
        assert len(old_attempts) == len(new_attempts)
        assert new_manifest['status']=='completed'
        for a,b in zip(old_attempts,new_attempts):
            assert a['start_pose']==b['start_pose'] and a['target_pose']==b['target_pose']
            if a['outcome']=='saved':
                assert b['outcome']=='saved', 'Previously saved request regressed'
        old_paths = [r for r in records(old/'optimizer_trace.jsonl') if r['kind']=='initial_path']
        new_paths = [r for r in records(new/'optimizer_trace.jsonl') if r['kind']=='initial_path']
        assert len(old_paths)==len(new_paths)==len(old_attempts)
        changed = []
        accepted = [r for r in new_checks if r['pair_feasible']]
        for a,b,candidate in zip(old_paths,new_paths,accepted):
            assert a['poses'][:-1] == b['poses'][:-1], 'A* prefix changed'
            assert a['poses'][-1][:2] == b['poses'][-1][:2], 'Goal XY changed'
            assert abs(math.remainder(a['poses'][-1][2]-b['poses'][-1][2],2*math.pi)) < 1e-12
            assert b['max_yaw_jump'] < math.pi/2
            if abs(a['final_yaw_jump'])>math.pi:
                changed.append({'candidate_request':candidate['candidate_request'],
                    'before_final_yaw_jump':a['final_yaw_jump'],
                    'after_final_yaw_jump':b['final_yaw_jump']})
            else:
                assert a['poses']==b['poses']
        errors = []
        verifier.verify_split(new/'dataset','train',1,new_manifest['outputs']['train_paths'],
                              'simulator_raw_train_development',errors)
        assert not errors, errors
        results.append({'map':name,'candidates':len(new_checks),'precheck_rejected':len(new_checks)-len(accepted),
            'actual_planning_requests':len(new_attempts),
            'before_saved':sum(a['outcome']=='saved' for a in old_attempts),
            'after_saved':new_manifest['outputs']['train_paths'],
            'before_outcomes':[a['outcome'] for a in old_attempts],
            'after_outcomes':[a['outcome'] for a in new_attempts],
            'yaw_jump_corrections':changed,'output_verification_errors':errors})
    result = {'only_goal_append_order_changed':True,'parameters_identical':True,
              'astar_prefixes_identical':True,'physical_goal_poses_identical':True,
              'previous_successes_retained':True,'results':results}
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
