"""Run the user-approved 100-task, four-method, three-replay comparison."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'simulation/ros_ws/runtime/forest_hab_teb100_repeat3_20261103'
TEMPLATE = ROOT/'simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb20_20261102'
CAP = ROOT/'simulation/ros_ws/runtime/forest_hab_15_9_9p1_cap20_20261102'
PYTHON = '/home/sdu/miniconda3/envs/vim/bin/python'
METHODS = ['path_meanflow', 'uneven_planner', 't_hybrid_astar', 'neural_astar']
SEED = 20261103
COUNT = 100
REPEATS = 3
CRITERIA = dict(settle_s=8., base_clearance_m=.30, max_position_drift_m=.75,
    max_linear_speed_mps=.05, max_angular_speed_radps=.10, max_yaw_error_rad=.35,
    endpoints=['start', 'goal'])


def write(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(payload, indent=2)+'\n')
    temporary.replace(path)


def progress(stage, **details):
    write(RUN/'RUN_STATE.json', dict(stage=stage, updated_local=datetime.now().astimezone().isoformat(), **details))
    print(json.dumps(dict(stage=stage, **details)), flush=True)


def first_valid_prefix(candidates, results, count):
    """Only a completely checked prefix may contribute to the frozen sample."""
    selected = []
    for candidate in candidates:
        candidate_id = candidate['task_id']
        if candidate_id not in results:
            break
        if results[candidate_id]['valid']:
            selected.append(candidate)
        if len(selected) == count:
            return selected
    return None


def unit(role, worker):
    return f'mpt-teb100-r3-20261103-{role}-{worker}'


def launch(name, script, log):
    subprocess.run(['systemd-run', '--user', '--property=RemainAfterExit=yes',
        '--unit='+name, '--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(log), '--property=StandardError=inherit',
        '/bin/bash', str(script)], check=True)


def states(names):
    result = []
    for name in names:
        output = subprocess.check_output(['systemctl', '--user', 'show', name+'.service',
            '-p', 'ActiveState', '-p', 'SubState', '-p', 'ExecMainStatus'], text=True)
        result.append(dict(line.split('=', 1) for line in output.splitlines() if '=' in line))
    return result


def stop(names):
    for name in reversed(names):
        subprocess.run(['systemctl', '--user', 'stop', name+'.service'], check=False)


def ml_env():
    env = os.environ.copy()
    env.update(LD_LIBRARY_PATH='/home/sdu/miniconda3/envs/vim/lib',
        PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python', CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        MPLCONFIGDIR='/tmp/mpt-teb100-20261103-mpl', PYTHONUNBUFFERED='1')
    return env


def ml(action):
    subprocess.run([PYTHON, '-u', '-m', 'simulation.teb100_actions', action],
                   cwd=ROOT, env=ml_env(), check=True)


def prepare():
    RUN.mkdir(exist_ok=False)
    checkpoint = ROOT/'data/path_meanflow_forest_hab_15_9_9p1_20261101/stage2_best.pth'
    shutil.copy2(checkpoint, RUN/'frozen_stage2.pth')
    shutil.copy2(ROOT/'baselines/checkpoints/neural_astar_mpt.pth', RUN/'frozen_neural_astar.pth')
    shutil.copy2(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz', RUN/'frozen_grid.npz')
    protocol = dict(created_local=datetime.now().astimezone().isoformat(),
        evidence_label='paired_simulation_diagnostic_not_formal_final_evidence',
        authorization='User approved 100 fixed tasks x four methods x three fixed-path replays',
        count=COUNT, repeats=REPEATS, methods=METHODS, seed=SEED, candidate_count=200,
        selection='first100 valid candidates in fully checked frozen candidate order; both endpoints checked without planning',
        setup_criteria=CRITERIA, source_seed=20260831, workers=2,
        controller='system upstream TEB0.9.1', physics_time_step=.001, physics_max_update_rate=1000,
        navigation_simulation_budget_s=60., fixed_settling_s=[8.,8.],
        position_tolerance_m=.35, yaw_tolerance_rad=.35,
        methods_order='cyclic rotation by task_id + replay_index; all methods and replays for a task stay on the same worker',
        no_path_denominator='100 tasks per method, 300 task-replays per method; no-path counts unsuccessful in every replay',
        statistics='bootstrap task means and paired method differences over100 tasks; three replays are not independent tasks',
        maximum_navigation_replays=1200, source_checkpoint=str(checkpoint),
        frozen_checkpoint=str(RUN/'frozen_stage2.pth'), protected_final_access=False,
        map_scope='existing map_my central20m crop; new tasks on same map, not unseen-map generalization',
        offline_curvature='common200-point saved-path XY finite difference for all four methods, limits1.6 and2.1; separate from training analytic1001-point audit',
        collision_metric='not measured; obstacle-mask feasibility and body tilt reported separately')
    write(RUN/'protocol.json', protocol)
    for worker in range(2):
        config = RUN/f'worker_{worker}'; config.mkdir()
        for name in ['frozen_robot.urdf', 'frozen_move_base_parameters.json']:
            shutil.copy2(TEMPLATE/name, config/name)
        shutil.copytree(TEMPLATE/'ros_packages', config/'ros_packages', symlinks=True)
        for name in ['frozen_map_my_headless.launch', 'simulation.launch', 'preflight.py']:
            content = (TEMPLATE/name).read_text().replace(str(TEMPLATE), str(config))
            content = content.replace("previous = RUN.parent/'forest_hab_15_9_9p1_cap20_20261102'", f"previous = Path('{CAP}')")
            (config/name).write_text(content)
        port = 16100+worker*2
        env = (ROOT/'scripts/forest_hab_teb20_environment_20261102.sh').read_text()
        env = env.replace(str(TEMPLATE), str(config)).replace(':14720', f':{port}').replace(':14721', f':{port+1}')
        env = env.replace('simulation/ros_ws/runtime/cache', str(config.relative_to(ROOT)/'cache'))
        (config/'environment.sh').write_text(env)
        head = '#!/usr/bin/env bash\nset -euo pipefail\ncd /home/sdu/MPT\n'+f'source "{config}/environment.sh"\n'
        (config/'gazebo.sh').write_text(head+f'exec roslaunch "{config}/simulation.launch"\n')
        (config/'setup.sh').write_text(head+
            f'/usr/bin/python3 "{config}/preflight.py"\n'+
            '/usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/validate_task_setups.py '+
            f'--manifest "{RUN}/candidates.json" --output "{config}/setups.json" '+
            f'--check-goal --task-shard-count 2 --task-shard-index {worker} --settle-s 8\n')
        execute = head+f'/usr/bin/python3 "{config}/preflight.py"\n'
        for replay in range(REPEATS):
            execute += ('/usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py '+
                f'--manifest "{RUN}/manifest.json" --plans-dir "{RUN}/plans" '+
                f'--executions-dir "{RUN}/executions/repeat_{replay}" --methods '+ ' '.join(METHODS)+
                f' --task-shard-count 2 --task-shard-index {worker} --settle-mode fixed '+
                f'--rotate-method-order --method-order-offset {replay} --resume '+
                '--timeout-s 60 --reset-settle-s 8 --settle-s 8 '+
                '--goal-position-tolerance-m .35 --goal-yaw-tolerance-rad .35 '+
                '--max-consecutive-infrastructure-failures 1\n')
        (config/'execute.sh').write_text(execute)
    snapshot = RUN/'source_snapshot'
    sources = ['simulation/run_teb100_20261103.py', 'simulation/teb100_actions.py',
        'simulation/teb100_summary.py', 'simulation/preliminary_batch.py', 'simulation/live_planning.py',
        'simulation/ros_ws/src/mpt_simulation_bridge/scripts/validate_task_setups.py',
        'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py',
        'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_path_smoke.py',
        'map_config.py', 'baselines/common.py', 'baselines/path_meanflow.py',
        'baselines/neural_astar.py', 'baselines/uneven.py', 'baselines/t_hybrid.py',
        'baselines/uneven_planner_ws/src/uneven_baseline_cli/config/run_all.yaml',
        'baselines/uneven_planner_ws/src/uneven_baseline_cli/launch/plan_once.launch',
        'baselines/t_hybrid_ws/src/Thybrid_astar/include/constants.h',
        'baselines/t_hybrid_ws/src/Thybrid_astar/launch/path_plan_eval.launch']
    for name in sources:
        dest = snapshot/name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dest)


def setup_selection():
    candidates = json.loads((RUN/'candidates.json').read_text())
    active = []
    try:
        for worker in range(2):
            config = RUN/f'worker_{worker}'
            for role, script in [('setup-world', 'gazebo.sh'), ('setup', 'setup.sh')]:
                name = unit(role, worker); active.append(name)
                launch(name, config/script, config/(role+'.log'))
        previous = None
        while True:
            results = {}
            for worker in range(2):
                path = RUN/f'worker_{worker}/setups.json'
                if path.exists():
                    data = json.loads(path.read_text())
                    results.update({r['candidate_task_id']:r for r in data['tasks']})
            current = (len(results), sum(r['valid'] for r in results.values()))
            if current != previous:
                progress('checking_endpoint_placements', checked=current[0], valid=current[1], target=COUNT)
                previous = current
            selected = first_valid_prefix(candidates['tasks'], results, COUNT)
            if selected is not None:
                final = dict(candidates, manifest_version=3, task_count=COUNT, methods=METHODS,
                    setup_filter=dict(criteria=CRITERIA, selection='first100 valid in checked frozen prefix; no planning outcomes used'))
                final['tasks'] = [dict(t, candidate_task_id=t['task_id'], task_id=i) for i,t in enumerate(selected)]
                write(RUN/'setup_results.json', dict(criteria=CRITERIA, tasks=list(results.values()),
                    candidate_count=200, checked=len(results), selected_candidate_ids=[t['task_id'] for t in selected]))
                write(RUN/'manifest.json', final)
                return
            setup_states = states([unit('setup', w) for w in range(2)])
            if any(s['ExecMainStatus']!='0' or s['ActiveState']=='failed' for s in setup_states):
                raise RuntimeError('endpoint setup worker failed: '+str(setup_states))
            if all(s['SubState']=='exited' for s in setup_states):
                raise RuntimeError('fewer than100 valid endpoint pairs in the frozen200 candidates')
            time.sleep(5)
    finally:
        stop(active)


def execute():
    active = []
    try:
        for worker in range(2):
            config = RUN/f'worker_{worker}'
            name = unit('world', worker); active.append(name)
            launch(name, config/'gazebo.sh', config/'execution-world.log')
        for worker in range(2):
            config = RUN/f'worker_{worker}'
            name = unit('execute', worker); active.append(name)
            launch(name, config/'execute.sh', config/'execute.log')
        previous = None
        while True:
            ss = states([unit('execute', w) for w in range(2)])
            if any(s['ExecMainStatus']!='0' or s['ActiveState']=='failed' for s in ss):
                raise RuntimeError('navigation worker failed: '+str(ss))
            count = len(list((RUN/'executions').glob('repeat_*/*/task_*.json')))
            if count != previous:
                progress('executing_replays', completed=count,
                    planned_navigation_replays=json.loads((RUN/'planning_complete.json').read_text())['replays'])
                previous = count
            if all(s['SubState']=='exited' for s in ss):
                break
            time.sleep(15)
    finally:
        stop(active)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-execution', action='store_true')
    args = parser.parse_args()
    if args.resume_execution:
        # Completed successes and ordinary failures are kept by --resume in
        # each worker. Only absent or infrastructure-failed replays run again.
        for name in ['manifest.json', 'planning_complete.json', 'offline_comparison.json']:
            if not (RUN/name).is_file():
                raise RuntimeError('Cannot resume without '+name)
    else:
        prepare()
    try:
        if args.resume_execution:
            progress('resuming_missing_replays')
        else:
            progress('generating_frozen_candidates')
            ml('candidates')
            setup_selection()
            progress('planning_fixed_paths', tasks=COUNT)
            ml('plan')
            progress('computing_offline_metrics')
            ml('offline')
        execute()
        progress('summarizing')
        subprocess.run(['/usr/bin/python3', '-m', 'simulation.teb100_summary'], cwd=ROOT, check=True)
        progress('completed')
    except BaseException as error:
        progress('failed', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
