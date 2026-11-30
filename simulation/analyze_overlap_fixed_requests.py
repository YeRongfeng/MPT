"""Check the one-change replay and independently inspect its saved artifacts."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent/'diagnostics/scout_overlap_fix_20261020'
VERIFIER = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/verify_public_20m_dataset.py')


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def main():
    before, after = ROOT/'control_v3', ROOT/'treatment'
    for directory in (before, after):
        assert json.loads((directory/'state.json').read_text())['status'] == 'completed'
    assert (before/'planner_params.yaml').read_bytes() == (after/'planner_params.yaml').read_bytes()
    spec = importlib.util.spec_from_file_location('legacy_dataset_verifier', VERIFIER)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rows = []
    for name in ('sim_raw_crop_000', 'sim_raw_crop_001'):
        a, b = before/name, after/name
        for file in ('inputs/map.pcd', 'inputs/map.npz', 'requests.json', 'replay_generator.py'):
            assert (a/file).read_bytes() == (b/file).read_bytes(), file
        old = json.loads((a/'dataset/experiment_manifest.json').read_text())
        new = json.loads((b/'dataset/experiment_manifest.json').read_text())
        assert len(old['attempts']) == len(new['attempts'])
        changes = []
        for i, (x, y) in enumerate(zip(old['attempts'], new['attempts']), 1):
            assert x['start_pose'] == y['start_pose'] and x['target_pose'] == y['target_pose']
            if x['outcome'] != y['outcome']:
                changes.append({'request': i, 'before': x['outcome'], 'after': y['outcome']})
        old_log, new_log = (a/'generation.log').read_text(), (b/'generation.log').read_text()
        # Detect a lifecycle/optimizer difference that would spoil single-change attribution.
        residual_pattern = r'reshx: ([^\n]+)'
        residuals_equal = re.findall(residual_pattern, old_log) == re.findall(residual_pattern, new_log)
        assert residuals_equal, 'Optimizer residual sequence changed; inspect before interpreting save gain.'
        errors = []
        path_count = new['outputs']['train_paths']
        files = verifier.verify_split(b/'dataset', 'train', 1, path_count,
                                     'simulator_raw_train_development', errors)
        assert not errors, errors
        rows.append({'name': name, 'requests': len(new['attempts']),
                     'before': dict(Counter(x['outcome'] for x in old['attempts'])),
                     'after': dict(Counter(x['outcome'] for x in new['attempts'])),
                     'outcome_changes': changes,
                     'optimizer_residual_sequences_identical': residuals_equal,
                     'old_overlap_rejections': old_log.count('Detected trajectory overlap:'),
                     'new_overlap_rejections': new_log.count('Detected nonlocal trajectory overlap:'),
                     'optimizer_iteration_failures_before': old_log.count('Trajectory optimization failed due to max iterations'),
                     'optimizer_iteration_failures_after': new_log.count('Trajectory optimization failed due to max iterations'),
                     'output_verification': files, 'output_verification_errors': errors})
    result = {'same_parameters': True, 'same_maps_and_requests': True, 'jobs': rows}
    save(ROOT/'comparison.json', result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
