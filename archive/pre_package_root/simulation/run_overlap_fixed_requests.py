"""Replay the previous 15 requests in order, irrespective of earlier saves."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import signal
import xml.etree.ElementTree as ET

from simulation.run_hab_only_generation_pilot import prepare, ROOT
from simulation.run_scout_real_generation_pilot import execute, handle_termination, save


REFERENCE = Path(__file__).resolve().parent/'diagnostics/scout_hab_only_generation_20261020'
GENERATOR = ROOT/'src/uneven_planner/plan_manager/scripts/terrain_dataset_generator.py'


def run(output, label, planner_prefix=None):
    scope, jobs = prepare(output)
    scope.update(evidence_label='fixed_15_train_requests_overlap_single_change_diagnostic',
                 implementation=label, requests_per_map=[5, 10],
                 stop_rule='Consume all fixed requests, irrespective of earlier saves',
                 comparison_boundary='Identical map bytes and all 15 requests in original order; no early stop after first save.')
    scope.pop('paths_per_map')
    if planner_prefix:
        scope['evidence_label'] = 'fixed_15_train_requests_read_only_optimizer_trace'
        scope['diagnostic_change'] = 'Read-only debugger breakpoints; algorithm and parameters unchanged'
    for job in jobs:
        directory = Path(job['directory'])
        old = json.loads((REFERENCE/job['name']/'dataset/experiment_manifest.json').read_text())
        requests = old['attempts']
        save(directory/'requests.json', requests)
        # Test-only copy: replace only pose sourcing and stop after the fixed list.
        # All original planning-result callbacks and save admission are retained.
        source = GENERATOR.read_text()
        marker = "if __name__ == '__main__':"
        assert source.count(marker) == 1
        injection = f'''
_fixed_requests = json.loads({json.dumps(json.dumps(requests))})
_original_generate_next_path = TerrainDatasetGenerator.generate_next_path

def _fixed_pose_pair(self):
    request = _fixed_requests[len(self.attempt_records)]
    self.current_pose_sampling_profile = request['sampling_profile']
    return request['start_pose'], request['target_pose']

def _fixed_next_path(self, event):
    if len(self.attempt_records) >= len(_fixed_requests):
        self.experiment_status = 'completed'
        self.write_experiment_manifest()
        rospy.signal_shutdown('fixed-request replay completed')
        return
    return _original_generate_next_path(self, event)

TerrainDatasetGenerator.generate_pose_pair = _fixed_pose_pair
TerrainDatasetGenerator.generate_next_path = _fixed_next_path

'''
        copied = directory/'replay_generator.py'
        copied.write_text('import sys\nsys.path.insert(0, '+repr(str(GENERATOR.parent))+')\n'+
                          source.replace(marker, injection+marker))
        copied.chmod(copied.stat().st_mode | 0o111)
        tree = ET.parse(output/'terrain_dataset_generation.launch')
        node = next(n for n in tree.getroot().findall('node')
                    if n.get('name') == 'terrain_dataset_generator')
        # ROS node discovery requires the type to remain package-relative.
        # Its resolved original executable becomes an unused argv entry.
        node.set('launch-prefix', 'python3 '+shlex.quote(str(copied)))
        if planner_prefix:
            planner = next(n for n in tree.getroot().findall('node')
                           if n.get('name') == 'only_planner')
            planner.set('launch-prefix', planner_prefix)
        frozen_main = directory/'frozen_main.launch'
        tree.write(frozen_main, encoding='unicode')
        tree = ET.parse(job['launch'])
        include = tree.getroot().find('include')
        include.set('file', str(frozen_main))
        next(a for a in include.findall('arg') if a.get('name') == 'train_paths_per_env').set(
            'value', str(len(requests)+1))
        tree.write(job['launch'], encoding='unicode')
        job['ros_port'] += 2
    save(output/'plan.json', {'scope': scope, 'jobs': jobs})
    execute(output, scope, jobs)
    state = json.loads((output/'state.json').read_text())
    results = []
    for job, runtime in zip(jobs, state['results']):
        directory = Path(job['directory'])
        manifest = json.loads((directory/'dataset/experiment_manifest.json').read_text())
        expected = json.loads((directory/'requests.json').read_text())
        actual = manifest['attempts']
        assert len(actual) == len(expected), (job['name'], len(actual), len(expected))
        assert all(a['start_pose'] == b['start_pose'] and a['target_pose'] == b['target_pose']
                   for a, b in zip(actual, expected)), 'Request mismatch'
        results.append({'name': job['name'], 'runtime': runtime,
                        'outcomes': dict(Counter(a['outcome'] for a in actual)),
                        'request_outcomes': [a['outcome'] for a in actual],
                        'requests_exactly_match': True})
    save(output/'analysis.json', {'label': label, 'jobs': results})
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--label', choices=['before_overlap_fix', 'after_overlap_fix'], required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, handle_termination)
    run(args.output_dir.resolve(), args.label)


if __name__ == '__main__':
    main()
