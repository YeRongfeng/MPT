"""Bounded serial / two-world / stable-reset throughput pilot, no new planning."""
import json
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT/'simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb20_20261102'
CAP = ROOT/'simulation/ros_ws/runtime/forest_hab_15_9_9p1_cap20_20261102'
RUN = ROOT/'simulation/ros_ws/runtime/efficiency_pilot_20261103'
TASK_IDS = [0, 3, 5, 8, 11, 14, 16, 19]  # rounded linspace(0,19,8), no outcome filtering
PHASES = [('serial_fixed', 1, 'fixed'), ('parallel_fixed', 2, 'fixed'),
          ('parallel_stable', 2, 'stable')]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def unit_name(phase, worker, role):
    return f'mpt-efficiency-20261103-{phase.replace("_","-")}-{worker}-{role}'


def prepare():
    RUN.mkdir(exist_ok=False)
    original=json.loads((TEMPLATE/'manifest.json').read_text())
    original.update(tasks=[t for t in original['tasks'] if t['task_id'] in TASK_IDS],
        task_count=8,methods=['path_meanflow'],experiment='efficiency_pilot')
    assert [t['task_id'] for t in original['tasks']] == TASK_IDS
    write_json(RUN/'manifest.json',original)
    plans=RUN/'plans/path_meanflow';plans.mkdir(parents=True)
    for tid in TASK_IDS:
        shutil.copy2(TEMPLATE/'plans/path_meanflow'/f'task_{tid:03d}.json',plans/f'task_{tid:03d}.json')
    write_json(RUN/'run_manifest.json',dict(created_local=datetime.now().astimezone().isoformat(),
        authorization='User approved trying simulation efficiency improvements',
        evidence_label='simulation_efficiency_pilot_not_performance_evidence',
        task_selection='rounded linspace over original20 task indices, fixed before pilot',
        task_ids=TASK_IDS,phases=PHASES,maximum_new_executions=24,new_inference=0,
        physics_step_s=.001,physics_max_update_rate=1000,timeout_simulation_s=60,
        position_tolerance_m=.35,yaw_tolerance_rad=.35,
        fixed_wait_s=[8,8],stable_minimum_sim_s=2,stable_window_sim_s=1,
        stable_linear_speed_limit=.05,stable_angular_speed_limit=.1,
        controller_restart_retained=True,protected_final_access=False))
    for phase_index,(phase,count,mode) in enumerate(PHASES):
        phase_dir=RUN/phase;phase_dir.mkdir()
        for worker in range(count):
            config=phase_dir/f'worker_{worker}';config.mkdir()
            for name in ['frozen_robot.urdf','frozen_move_base_parameters.json']:
                shutil.copy2(TEMPLATE/name,config/name)
            shutil.copytree(TEMPLATE/'ros_packages',config/'ros_packages',symlinks=True)
            for name in ['frozen_map_my_headless.launch','simulation.launch','preflight.py']:
                content=(TEMPLATE/name).read_text().replace(str(TEMPLATE),str(config))
                if name=='preflight.py':
                    content=content.replace("previous = RUN.parent/'forest_hab_15_9_9p1_cap20_20261102'",
                                            f"previous = Path('{CAP}')")
                (config/name).write_text(content)
            port=15900+phase_index*20+worker*2
            env=(ROOT/'scripts/forest_hab_teb20_environment_20261102.sh').read_text()
            env=env.replace(str(TEMPLATE),str(config)).replace(':14720',f':{port}').replace(':14721',f':{port+1}')
            env=env.replace('simulation/ros_ws/runtime/cache',str(config.relative_to(ROOT)/'cache'))
            (config/'environment.sh').write_text(env)
            (config/'gazebo.sh').write_text(
                '#!/usr/bin/env bash\nset -euo pipefail\ncd /home/sdu/MPT\n'
                f'source "{config}/environment.sh"\nexec roslaunch "{config}/simulation.launch"\n')
            (config/'run.sh').write_text(
                '#!/usr/bin/env bash\nset -euo pipefail\ncd /home/sdu/MPT\n'
                f'source "{config}/environment.sh"\n'
                f"trap 'systemctl --user stop {unit_name(phase,worker,'gazebo')}.service' EXIT\n"
                f'/usr/bin/python3 "{config}/preflight.py"\n'
                '/usr/bin/python3 simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py '
                f'--manifest "{RUN}/manifest.json" --plans-dir "{RUN}/plans" '
                f'--executions-dir "{phase_dir}/executions" --methods path_meanflow '
                f'--task-shard-index {worker} --task-shard-count {count} --settle-mode {mode} '
                '--timeout-s 60 --reset-settle-s 8 --settle-s 8 '
                '--goal-position-tolerance-m .35 --goal-yaw-tolerance-rad .35 '
                '--max-consecutive-infrastructure-failures 1\n')
    snapshot=RUN/'source_snapshot'
    for name in ['simulation/run_efficiency_pilot_20261103.py','simulation/reset_settling.py',
                 'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py',
                 'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_path_smoke.py',
                 'tests/test_simulation_efficiency.py']:
        dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)


def launch(unit, script, logfile):
    subprocess.run(['systemd-run','--user',f'--unit={unit}',
        '--property=WorkingDirectory=/home/sdu/MPT',f'--property=StandardOutput=append:{logfile}',
        '--property=StandardError=inherit','/bin/bash',str(script)],check=True)


def state(unit):
    out=subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '-p','ActiveState','-p','ExecMainStatus'],text=True)
    return dict(line.split('=',1) for line in out.splitlines() if '=' in line)


def run_phase(phase, count, mode):
    active=[]
    try:
        for worker in range(count):
            config=RUN/phase/f'worker_{worker}'
            unit=unit_name(phase,worker,'gazebo');active.append(unit)
            launch(unit,config/'gazebo.sh',config/'gazebo.log')
        for worker in range(count):
            config=RUN/phase/f'worker_{worker}'
            unit=unit_name(phase,worker,'execution');active.append(unit)
            launch(unit,config/'run.sh',config/'execution.log')
        executions=[unit_name(phase,w,'execution') for w in range(count)]
        while True:
            states=[state(unit) for unit in executions]
            for unit,s in zip(executions,states):
                if s['ActiveState'] in ('failed','inactive') and s['ExecMainStatus']!='0':
                    raise RuntimeError(f'{unit} failed: {s}')
            if all(s['ActiveState']=='inactive' for s in states):break
            time.sleep(5)
    finally:
        for unit in reversed(active):
            subprocess.run(['systemctl','--user','stop',unit+'.service'],check=False)


def summarize():
    result={};rows_by_phase={}
    for phase,count,mode in PHASES:
        directory=RUN/phase
        rows=[json.loads((directory/'executions/path_meanflow'/f'task_{tid:03d}.json').read_text()) for tid in TASK_IDS]
        assert all(r['status']!='infrastructure_failure' for r in rows)
        rows_by_phase[phase]=rows
        names=['execution_index.json'] if count==1 else [f'execution_index.shard_{i}_of_{count}.json' for i in range(count)]
        indices=[json.loads((directory/'executions'/n).read_text()) for n in names]
        selected=[tid for item in indices for tid in item['selected_task_ids']]
        assert sorted(selected)==sorted(TASK_IDS) and len(set(selected))==8
        duration=max(i['batch_finished_epoch_s'] for i in indices)-min(i['batch_started_epoch_s'] for i in indices)
        rtf=[r['simulation_time_s']/r['wall_time_s'] for r in rows]
        result[phase]=dict(episodes=8,workers=count,settle_mode=mode,
            execution_makespan_s=duration,episodes_per_hour=8*3600/duration,
            success=sum(r['status']=='succeeded' for r in rows),
            median_preparation_s=float(np.median([r['setup_timings']['total_preparation_wall_time_s'] for r in rows])),
            median_settling_s=float(np.median([r['reset_settling']['wall_time_s'] for r in rows])),
            minimum_navigation_real_time_factor=min(rtf),median_navigation_real_time_factor=float(np.median(rtf)))
    for phase in ['parallel_fixed','parallel_stable']:
        comparisons=list(zip(rows_by_phase['serial_fixed'],rows_by_phase[phase]))
        result[phase].update(speedup_vs_serial=result['serial_fixed']['execution_makespan_s']/result[phase]['execution_makespan_s'],
            outcomes_agree=sum(a['status']==b['status'] for a,b in comparisons),
            maximum_start_xy_difference_m=max(float(np.hypot(a['start']['x']-b['start']['x'],a['start']['y']-b['start']['y'])) for a,b in comparisons),
            maximum_start_yaw_difference_rad=max(float(abs(np.arctan2(np.sin(a['start']['yaw']-b['start']['yaw']),np.cos(a['start']['yaw']-b['start']['yaw'])))) for a,b in comparisons))
    write_json(RUN/'comparison.json',dict(complete=True,phases=result,task_ids=TASK_IDS,
        limitations='Eight-task efficiency pilot, not statistical proof of outcome equivalence; no large experiment launched'))
    names=list(result)
    lines=['# 仿真效率小规模验证','',
        '8个按原索引均匀抽取的固定任务，每阶段相同路径；24次回放，原版TEB与物理/成功判据相同。',
        '吞吐时间包含每条复位、控制器重启与执行，另行启动世界和预检的时间不计入稳态吞吐。','',
        '| 指标 | 串行固定等待 | 两路固定等待 | 两路稳定检测 |','| --- | ---: | ---: | ---: |']
    for label,key,fmt in [('执行阶段总耗时s','execution_makespan_s','.2f'),
        ('吞吐：条/小时','episodes_per_hour','.1f'),('成功数/8','success','d'),
        ('准备耗时中位数s','median_preparation_s','.2f'),('复位等待中位数s','median_settling_s','.2f'),
        ('导航实时率最小值','minimum_navigation_real_time_factor','.3f')]:
        lines.append('| '+label+' | '+' | '.join(format(result[n][key],fmt) for n in names)+' |')
    lines.append('| 相对串行加速比 | 1.00 | '+' | '.join(f'{result[n]["speedup_vs_serial"]:.2f}' for n in names[1:])+' |')
    lines += ['', '并行/稳定检测的逐任务结果一致数、实际起点差和原始轨迹见comparison.json与各阶段executions。',
        '稳定检测采用原起点验收速度阈值0.05m/s、0.1rad/s，至少2秒仿真时间并持续稳定1秒；最大等待仍为16秒。',
        '控制器仍逐条重启。没有提高仿真倍率、改变物理步长或缩短60秒导航预算。',
        '小样本结果只验证运行与吞吐，不能保证与旧协议在大样本上统计等价。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(RUN/'completion.json',dict(complete=True,completed_local=datetime.now().astimezone().isoformat(),
        new_executions=24,new_inference=0,large_experiment_started=False))
    print(json.dumps(result),flush=True)


def main():
    prepare()
    for phase,count,mode in PHASES:
        write_json(RUN/'RUN_STATE.json',dict(phase=phase,status='running'))
        print('Starting '+phase,flush=True)
        run_phase(phase,count,mode)
    summarize()
    write_json(RUN/'RUN_STATE.json',dict(phase='completed',status='completed'))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda signum,frame:(_ for _ in ()).throw(KeyboardInterrupt()))
    main()
