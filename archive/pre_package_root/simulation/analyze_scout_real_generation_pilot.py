"""Summarize the fixed real-training-crop pilot without changing its data."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np

from geometry.scout_generation import ScoutGenerationAudit


VERIFIER = Path('/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/verify_public_20m_dataset.py')


def analyze(root):
    plan = json.loads((root/'plan.json').read_text())
    state = json.loads((root/'state.json').read_text())
    if state['status'] != 'completed':
        raise ValueError('Wait for the bounded pilot to finish before final analysis')
    spec = importlib.util.spec_from_file_location('pilot_dataset_verifier', VERIFIER)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rows = []
    for job, runtime in zip(plan['jobs'], state['results']):
        dataset = Path(job['directory'])/'dataset'
        manifest = json.loads((dataset/'experiment_manifest.json').read_text())
        errors = []
        verified = verifier.verify_split(dataset, 'train', 1, 1, job['source_site'], errors)
        env = dataset/'train'/f"env{job['environment_id']:06d}"
        with (env/'map.p').open('rb') as handle:
            metadata = pickle.load(handle)
        tensor = metadata['tensor']
        grid = {name: tensor[..., i] for i, name in enumerate(
            ('elevation', 'normal_x', 'normal_y', 'normal_z'))}
        grid.update({key: metadata[key] for key in ('bounds', 'resolution', 'valid_mask', 'observed_mask')})
        with np.load(env/metadata['collision_points_file']) as cloud:
            audit = ScoutGenerationAudit(grid, cloud['points'], contract=metadata['generation_contract'])
        starts = []
        for attempt in manifest['attempts']:
            result = audit.audit_poses(np.asarray([attempt['start_pose']]))
            starts.append({'attempt_id': attempt['attempt_id'], 'outcome': attempt['outcome'],
                           'start_valid': result['valid'], 'start_rejection': result.get('reason'),
                           'saved_rejection': attempt.get('scout_audit', {}).get('reason'),
                           'first_invalid_sample': attempt.get('scout_audit', {}).get('raw', {}).get('first_invalid_sample')})
        outcomes = Counter(a['outcome'] for a in manifest['attempts'])
        rejections = Counter(a.get('scout_audit', {}).get('reason') for a in manifest['attempts']
                             if a['outcome'] == 'scout_admission_rejected')
        rows.append({'name': job['name'], 'runtime': runtime, 'verification': verified,
                     'verification_errors': errors, 'attempts': len(starts), 'outcomes': dict(outcomes),
                     'admission_rejections': dict(rejections),
                     'independently_invalid_start_count': sum(not a['start_valid'] for a in starts),
                     'start_audits': starts, 'retry_statistics': manifest['retry_statistics']})
    totals = Counter()
    reasons = Counter()
    for row in rows:
        totals.update(row['outcomes'])
        reasons.update(row['admission_rejections'])
    attempts = sum(row['attempts'] for row in rows)
    paths = sum(row['runtime']['paths_saved'] for row in rows)
    return {'evidence_label': plan['scope']['evidence_label'], 'scope': plan['scope'], 'jobs': rows,
            'total_attempts': attempts, 'paths_saved': paths, 'target_paths': len(rows),
            'observed_saved_per_attempt': paths/attempts if attempts else None,
            'outcomes': dict(totals), 'admission_rejections': dict(reasons),
            'independently_invalid_start_count': sum(row['independently_invalid_start_count'] for row in rows),
            'wall_seconds_including_startup_and_cleanup': sum(row['runtime']['wall_seconds'] for row in rows),
            'training_loader_check': 'not_run_no_saved_paths' if not paths else 'pending',
            'optimizer_steps': 0, 'full_dataset_ready': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot_root', type=Path)
    args = parser.parse_args()
    result = analyze(args.pilot_root.resolve())
    output = args.pilot_root/'analysis.json'
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('jobs', 'scope')}, indent=2))


if __name__ == '__main__':
    main()
