"""Verify endpoint precheck correctness, denominators, and bounded sampler outputs."""
import ast
import importlib.util
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent/'diagnostics/scout_endpoint_precheck_20261020'
CONTROL = ROOT.parent/'scout_overlap_fix_20261020/treatment'
PLANNER = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager')


def load(path):
    return json.loads(path.read_text())


def main():
    parameters = (CONTROL/'planner_params.yaml').read_bytes()
    assert (PLANNER/'params/data_generation_fixed.yaml').read_bytes() == parameters
    old_ast = ast.parse((ROOT/'before/scripts/terrain_dataset_generator.py').read_text())
    new_ast = ast.parse((PLANNER/'scripts/terrain_dataset_generator.py').read_text())
    def geometry_function(tree):
        return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef)
                             and n.name == 'compute_map_yaw_bins'))
    assert geometry_function(old_ast) == geometry_function(new_ast), 'h/a/b or occupancy formula changed'
    spec = importlib.util.spec_from_file_location('legacy_verifier',PLANNER/'scripts/verify_public_20m_dataset.py')
    verifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(verifier)
    summaries = {}
    checks_by_id = {}
    for mode in ('fixed_candidates','sampler'):
        directory = ROOT/mode
        assert (directory/'planner_params.yaml').read_bytes() == parameters
        state = load(directory/'state.json')
        assert state['status'] == 'completed'
        rows = []
        for runtime in state['results']:
            name = runtime['name']
            job = directory/name
            assert runtime['returncode'] == 0 and not runtime['wall_timeout']
            manifest = load(job/'dataset/experiment_manifest.json')
            assert manifest['status'] == 'completed'
            errors = []
            saved = manifest['outputs']['train_paths']
            verifier.verify_split(job/'dataset','train',1,saved,
                                  'simulator_raw_train_development',errors)
            assert not errors, errors
            for file in ('inputs/map.pcd','inputs/map.npz'):
                assert (job/file).read_bytes() == (CONTROL/name/file).read_bytes()
            row = {'map':name,'saved':saved,'planning_requests':len(manifest['attempts']),
                   'planning_failures':sum(a['outcome']=='planning_failed' for a in manifest['attempts']),
                   'endpoint_sampling':manifest['endpoint_sampling'],
                   'wall_seconds':runtime['wall_seconds'], 'output_verification_errors':errors}
            if mode == 'fixed_candidates':
                checks = [json.loads(s) for s in (job/'endpoint_checks.jsonl').read_text().splitlines()]
                requests = load(job/'candidate_requests.json')
                old = load(CONTROL/name/'dataset/experiment_manifest.json')['attempts']
                assert len(checks) == len(requests) == len(old)
                assert all(a['start_pose']==b['start_pose'] and a['target_pose']==b['target_pose']
                           for a,b in zip(requests,old))
                for i,(check,request) in enumerate(zip(checks,requests),1):
                    assert check['candidate_request'] == i
                    assert check['start_pose'] == request['start_pose']
                    assert check['target_pose'] == request['target_pose']
                    assert len(check['queries']) == 2
                    assert all(q['success'] and q['map_version']==1 for q in check['queries'])
                    checks_by_id[(name,i)] = check
                accepted = [r for c,r in zip(checks,requests) if c['pair_feasible']]
                accepted_control = [r for c,r in zip(checks,old) if c['pair_feasible']]
                assert len(accepted) == len(manifest['attempts'])
                for expected, actual in zip(accepted_control,manifest['attempts']):
                    assert actual['start_pose'] == expected['start_pose'] and actual['target_pose'] == expected['target_pose']
                    assert actual['outcome'] == expected['outcome']
                rejected = [i for i,c in enumerate(checks,1) if not c['pair_feasible']]
                assert all(old[i-1]['outcome']=='planning_failed' for i in rejected)
                assert row['endpoint_sampling']['pairs_rejected'] == len(rejected)
                assert row['endpoint_sampling']['pairs_sampled'] == len(requests)
                row['candidate_requests'] = len(requests)
                row['rejected_candidate_requests'] = rejected
                row['precheck_seconds'] = sum(c['seconds'] for c in checks)
                row['previously_saved_requests_retained'] = sum(r['outcome']=='saved' for r in accepted_control)
            else:
                assert saved == 1
                for attempt in manifest['attempts']:
                    assert 'endpoint_precheck' in attempt['sampling_profile']
            rows.append(row)
        summaries[mode] = rows
    # Compare new query values to previously observed real optimizer boundary residuals.
    known = [('sim_raw_crop_000',3,0,5,.03327887472735255),
             ('sim_raw_crop_001',7,1,1,2.3805438355743114),
             ('sim_raw_crop_001',8,1,5,.03993058178875622)]
    for name,index,role,component,expected in known:
        query = checks_by_id[(name,index)]['queries'][role]
        assert not query['endpoint_feasible']
        assert math.isclose(query['residuals'][component],expected,rel_tol=1e-12,abs_tol=1e-12)
    result = {'production_parameters_unchanged':True,'geometry_formula_unchanged':True,
              'known_three_impossible_endpoints_rejected_with_matching_backend_values':True,
              'results':summaries}
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
