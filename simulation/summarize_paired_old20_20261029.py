"""Summarize all frozen-task outcomes; never select tasks using their results."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

RUN = Path('/home/sdu/MPT/simulation/ros_ws/runtime/paired_old20_replay_20261029')


def metrics(rows):
    def median(key, selected=None):
        selected = rows if selected is None else selected
        values = [r[key] for r in selected if r.get(key) is not None]
        return float(np.median(values)) if values else None
    successes = [r for r in rows if r['status'] == 'succeeded']
    return dict(tasks=len(rows), success=len(successes),
        position_pass=sum(r['endpoint_position_pass'] for r in rows),
        yaw_pass=sum(r['endpoint_yaw_pass'] for r in rows),
        timeouts=sum(r['timed_out'] for r in rows),
        endpoint_error_m=median('endpoint_error_m'),
        endpoint_yaw_error_rad=median('endpoint_yaw_error_rad'),
        tracking_rmse_m=median('tracking_rmse_m'),
        successful_navigation_time_s=median('simulation_time_s', successes),
        body_tilt_over_90deg=sum(any(np.cos(s['roll'])*np.cos(s['pitch']) < 0
                                    for s in r['samples']) for r in rows))


def main():
    manifest = json.loads((RUN/'manifest.json').read_text())
    tasks = manifest['tasks']
    directories = {
        'historical_previous': RUN.parent/'preliminary_map_my_yaw_setup_v2_20260901/executions/path_meanflow',
        'paired_previous': RUN/'executions/mpt_previous',
        'paired_current': RUN/'executions/mpt_current'}
    outcomes = {label: [json.loads((directory/f'task_{t["task_id"]:03d}.json').read_text())
                       for t in tasks] for label, directory in directories.items()}
    assert len(tasks) == 20
    assert all(r['status'] != 'infrastructure_failure' for rows in outcomes.values() for r in rows)
    result = {label: metrics(rows) for label, rows in outcomes.items()}
    paired = []
    for index, task in enumerate(tasks):
        paired.append(dict(task_id=task['task_id'],
            **{label:rows[index]['status'] for label, rows in outcomes.items()}))
    wins = sum(r['paired_previous'] != 'succeeded' and r['paired_current'] == 'succeeded' for r in paired)
    losses = sum(r['paired_previous'] == 'succeeded' and r['paired_current'] != 'succeeded' for r in paired)
    start_xy_differences = []
    start_yaw_differences = []
    for old, new in zip(outcomes['paired_previous'], outcomes['paired_current']):
        a, b = old['start'], new['start']
        start_xy_differences.append(float(np.hypot(a['x']-b['x'], a['y']-b['y'])))
        delta = a['yaw']-b['yaw']
        start_yaw_differences.append(float(abs(np.arctan2(np.sin(delta), np.cos(delta)))))
    summary = dict(evidence_label='simulation_preliminary_diagnostic_not_formal_evidence',
        complete=True, completed_local=datetime.now().isoformat(), manifest=str(RUN/'manifest.json'),
        metrics=result, per_task_outcomes=paired,
        paired_start_xy_difference_max_m=max(start_xy_differences),
        paired_start_yaw_difference_max_rad=max(start_yaw_differences),
        current_only_successes=wins, previous_only_successes=losses,
        runtime_control='previous and current saved paths replayed under one recovered configuration',
        limitation='model-version comparison; not h/a/b-only ablation; historical microscopic physics state unavailable',
        collision_rate=None, protected_final_access=False)
    (RUN/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# 旧20组条件下的旧、新模型配对复测','',
        '固定旧20组任务、map_my地形、Scout车辆、CAP库与参数、60秒导航预算、0.35m/0.35rad终点阈值。',
        '每组先回放旧模型保存路径，再复位回放当前模型保存路径；两版均为20/20有路径。',
        '沿用原始复位脚本：地形法向对齐、离地0.30m、清零轮子速度、复位等待8s，再等待8s，每条任务重启move_base。',
        '初始出生恢复为旧启动的(0,0,5m,yaw=0)，而非上一轮的新首任务起点。', '',
        '| 指标 | 旧版历史记录 | 旧版本轮复测 | 新版本轮复测 |',
        '| --- | ---: | ---: | ---: |']
    specs=[('闭环成功','success','count'),('终点位置通过','position_pass','count'),
           ('终点朝向通过','yaw_pass','count'),('导航超时数','timeouts','integer'),
           ('终点位置误差中位数 m','endpoint_error_m','float'),
           ('终点朝向误差中位数 rad','endpoint_yaw_error_rad','float'),
           ('跟踪RMSE中位数 m（含失败）','tracking_rmse_m','float'),
           ('成功导航时间中位数 s','successful_navigation_time_s','float'),
           ('车身倾角曾超过90°的任务数','body_tilt_over_90deg','integer')]
    for label,key,kind in specs:
        values=[]
        for group in directories:
            value=result[group][key]
            values.append('—' if value is None else f'{value}/20 ({value/20:.0%})' if kind=='count'
                          else str(value) if kind=='integer' else f'{value:.3f}')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    lines += ['',f'配对结果：仅新版成功 {wins} 组，仅旧版成功 {losses} 组。', '',
        f'实际开始导航时，同组两版的最大起点位置差为{max(start_xy_differences):.4f}m，最大朝向差为{max(start_yaw_differences):.4f}rad。', '',
        '终点误差与RMSE覆盖全部20条执行，成功导航时间仅覆盖各自成功子集，不能直接作速度提升结论。',
        '本轮直接回放已保存的旧/新全局路径，不重新随机生成，不筛任务，不重试正常失败，不调CAP。',
        '历史ODE微观状态/随机种子未保存，且历史运行穿插四种方法，不能声称逐位复原旧物理状态；旧模型本轮复测用于检查运行波动。',
        '恢复依据和基础设施差异见run_manifest.json，实际参数、物理步长和库见controller_preflight.json。',
        '模型版本同时包含数据、训练过程、h/a/b、曲率约束等变化，因此此实验不是仅改变h/a/b的消融。',
        '碰撞率未测。车身倾角>90°依据执行采样的cos(roll)*cos(pitch)<0计算，不能当碰撞率。', '',
        '| task | 旧历史 | 旧复测 | 新复测 |','| --- | --- | --- | --- |']
    for row in paired:
        lines.append('| '+str(row['task_id'])+' | '+' | '.join(
            '成功' if row[group]=='succeeded' else '失败' for group in directories)+' |')
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (RUN/'completion.json').write_text(json.dumps(dict(complete=True,
        completed_local=summary['completed_local'], tasks=20, executions=40,
        success_previous=result['paired_previous']['success'],
        success_current=result['paired_current']['success'], infrastructure_failures=0),indent=2)+'\n')
    print(json.dumps(summary['metrics'],indent=2),flush=True)


if __name__ == '__main__':
    main()
