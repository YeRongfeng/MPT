"""Bounded fixed-candidate and normal-sampler tests of backend endpoint screening."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import xml.etree.ElementTree as ET

from simulation.run_hab_only_generation_pilot import prepare, ROOT
from simulation.run_scout_real_generation_pilot import execute, handle_termination, save


REFERENCE = Path(__file__).resolve().parent/'diagnostics/scout_hab_only_generation_20261020'
GENERATOR = ROOT/'src/uneven_planner/plan_manager/scripts/terrain_dataset_generator.py'


def setup_fixed_candidates(output, jobs):
    for job in jobs:
        directory = Path(job['directory'])
        requests = json.loads((REFERENCE/job['name']/'dataset/experiment_manifest.json').read_text())['attempts']
        save(directory/'candidate_requests.json',requests)
        source = GENERATOR.read_text()
        injection = f'''
_candidate_requests = json.loads({json.dumps(json.dumps(requests))})
_candidate_poses = [pose for request in _candidate_requests
                    for pose in (request['start_pose'], request['target_pose'])]
_original_next = TerrainDatasetGenerator.generate_next_path
_original_pair_check = TerrainDatasetGenerator.endpoint_pair_is_feasible

def _fixed_candidate(self, ignored):
    cursor = getattr(self, '_candidate_cursor', 0)
    if cursor >= len(_candidate_poses):
        raise StopIteration('all frozen candidate endpoints consumed')
    self._candidate_cursor = cursor+1
    return tuple(_candidate_poses[cursor])

def _traced_pair_check(self, start, target, statistics):
    record = {{'candidate_request':self._candidate_cursor//2,
              'start_pose':list(start), 'target_pose':list(target), 'queries':[]}}
    original_query = self.endpoint_query_service
    def traced_query(*pose):
        response = original_query(*pose)
        record['queries'].append({{'pose':list(pose),
            'success':bool(response.success), 'map_version':int(response.map_version),
            'environment_id':int(response.environment_id),
            'endpoint_feasible':bool(response.endpoint_feasible),
            'rejections':list(response.endpoint_rejections),
            'residuals':list(response.endpoint_residuals)}})
        return response
    self.endpoint_query_service = traced_query
    started = time.monotonic()
    try:
        valid = _original_pair_check(self,start,target,statistics)
    finally:
        self.endpoint_query_service = original_query
    record['seconds'] = time.monotonic()-started
    record['pair_feasible'] = valid
    with open({str(directory/'endpoint_checks.jsonl')!r},'a') as stream:
        stream.write(json.dumps(record)+'\\n')
    return valid

def _fixed_next(self, event):
    if getattr(self,'_candidate_cursor',0) < len(_candidate_poses):
        try:
            return _original_next(self,event)
        except StopIteration:
            pass
    self.experiment_status = 'completed'
    self.write_experiment_manifest()
    rospy.signal_shutdown('all fixed candidate endpoints consumed')

TerrainDatasetGenerator.pose_from_stable_candidate = _fixed_candidate
TerrainDatasetGenerator.endpoint_pair_is_feasible = _traced_pair_check
TerrainDatasetGenerator.generate_next_path = _fixed_next

'''
        marker = "if __name__ == '__main__':"
        assert source.count(marker) == 1
        copied = directory/'fixed_candidate_generator.py'
        copied.write_text('import sys\nsys.path.insert(0,'+repr(str(GENERATOR.parent))+')\n'+source.replace(marker,injection+marker))
        tree = ET.parse(output/'terrain_dataset_generation.launch')
        generator = next(n for n in tree.getroot().findall('node')
                         if n.get('name') == 'terrain_dataset_generator')
        generator.set('launch-prefix','python3 '+str(copied))
        frozen = directory/'frozen_main.launch'
        tree.write(frozen,encoding='unicode')
        tree = ET.parse(job['launch'])
        include = tree.getroot().find('include')
        include.set('file',str(frozen))
        next(a for a in include.findall('arg') if a.get('name') == 'train_paths_per_env').set('value',str(len(requests)+1))
        tree.write(job['launch'],encoding='unicode')


def run(output, mode, planner_prefix=None):
    scope, jobs = prepare(output)
    scope.update(evidence_label='endpoint_precheck_'+mode+'_functional_train_diagnostic',
        implementation='old_flow_hab_plus_overlap_fix_plus_backend_endpoint_precheck',
        mode=mode, created_utc=datetime.now(timezone.utc).isoformat(),
        physical_thresholds_changed=False, optimizer_parameters_changed=False)
    for index,job in enumerate(jobs):
        job['ros_port'] = 11850+index
    if mode == 'fixed_candidates':
        scope.pop('paths_per_map')
        scope['candidate_requests_per_map'] = [5,10]
        scope['stop_rule'] = 'Consume all fixed candidate pairs, including precheck rejects, not only submitted plans'
        setup_fixed_candidates(output,jobs)
    if planner_prefix:
        for job in jobs:
            launch = Path(job['directory'])/'frozen_main.launch'
            tree = ET.parse(launch)
            planner = next(n for n in tree.getroot().findall('node')
                           if n.get('type') == 'only_planner_node')
            planner.set('launch-prefix', planner_prefix)
            tree.write(launch, encoding='unicode')
        scope['planner_prefix'] = planner_prefix
    save(output/'plan.json',{'scope':scope,'jobs':jobs})
    execute(output,scope,jobs)
    results = []
    for job in jobs:
        directory = Path(job['directory'])
        manifest = json.loads((directory/'dataset/experiment_manifest.json').read_text())
        results.append({'name':job['name'],'manifest_status':manifest['status'],
            'planning_requests':len(manifest['attempts']),
            'saved':manifest['outputs']['train_paths'],
            'endpoint_sampling':manifest['endpoint_sampling'],
            'outcomes':[a['outcome'] for a in manifest['attempts']]})
    save(output/'analysis.json',{'mode':mode,'results':results})
    print(json.dumps(results,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--mode',choices=['fixed_candidates','sample'],required=True)
    parser.add_argument('--planner-prefix')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,handle_termination)
    run(args.output_dir.resolve(),args.mode,args.planner_prefix)


if __name__ == '__main__':
    main()
