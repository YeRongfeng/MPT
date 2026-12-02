"""Bounded read-only debugger replay of the first two saved crop_000 requests."""
import argparse
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from simulation.run_scout_real_generation_pilot import execute, save, GENERATION_LAUNCH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    previous = Path(__file__).resolve().parent/'diagnostics/scout_sim_raw_generation_20261020_v2'
    original = json.loads((previous/'plan.json').read_text())
    source_job = original['jobs'][0]
    source_directory = Path(source_job['directory'])
    job_dir = output/'crop_000_first_two'
    job_dir.mkdir()
    shutil.copytree(source_directory/'inputs', job_dir/'inputs')
    shutil.copy2(previous/'planner_params.yaml', output/'planner_params.yaml')
    tree = ET.parse(GENERATION_LAUNCH)
    planner = next(n for n in tree.getroot().findall('node') if n.get('name')=='only_planner')
    commands = Path(__file__).resolve().parent/'scout_failure_trace.gdb'
    planner.set('launch-prefix', f'gdb -q --batch -x {commands} --args')
    copied_main = output/'instrumented.launch'
    tree.write(copied_main, encoding='unicode')
    wrapper = ET.parse(source_directory/'generate.launch')
    wrapper.getroot().find('include').set('file',str(copied_main))
    replacements = {'planner_params':output/'planner_params.yaml', 'dataset_dir':job_dir/'dataset',
                    'external_map_path':job_dir/'inputs/map.pcd', 'external_map_paths':job_dir/'inputs/map.pcd',
                    'train_external_map_paths':job_dir/'inputs/map.pcd','map_pcd':job_dir/'inputs/map.pcd',
                    'max_path_retries_before_regenerate':2}
    for arg in wrapper.getroot().find('include').findall('arg'):
        if arg.get('name') in replacements:
            arg.set('value',str(replacements[arg.get('name')]))
    launch = job_dir/'generate.launch'
    wrapper.write(launch,encoding='unicode')
    scope = dict(original['scope'])
    scope.update(evidence_label='fixed_request_debugger_replay_not_new_parameter_search',
                 maps=1,failed_attempt_limit_per_map=2,wall_seconds_per_map=180,
                 diagnostic_only_change='Debugger read-only breakpoints and two-request stop budget',
                 planner_profile_snapshot=str(output/'planner_params.yaml'))
    job = dict(source_job,directory=str(job_dir),launch=str(launch),ros_port=11844,name='crop_000_first_two')
    save(output/'plan.json',{'scope':scope,'jobs':[job]})
    os.environ['MPT_FAILURE_TRACE']=str(output)
    execute(output,scope,[job])


if __name__=='__main__':
    main()
