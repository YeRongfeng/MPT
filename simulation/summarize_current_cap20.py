"""Summarize the completed paired20 CAP run without changing its outcomes."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from simulation.preliminary_batch import summarize_batch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'simulation/ros_ws/runtime/forest_stage2_cap20_20261028'


def median(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    return float(np.median(values)) if values else None


def main():
    manifest = json.loads((RUN / 'manifest.json').read_text())
    summary = summarize_batch(RUN / 'manifest.json', plans_dir=RUN / 'plans',
                              executions_dir=RUN / 'executions')
    details = {}
    for method in manifest['methods']:
        plans = [json.loads((RUN / 'plans' / method / f'task_{t["task_id"]:03d}.json').read_text())
                 for t in manifest['tasks']]
        rows = []
        tilted_task_ids = []
        maximum_body_tilt_deg = 0.0
        for task, plan in zip(manifest['tasks'], plans):
            if not plan['found']:
                continue
            row = json.loads((RUN / 'executions' / method / f'task_{task["task_id"]:03d}.json').read_text())
            assert row['status'] != 'infrastructure_failure', (method, task['task_id'])
            rows.append(row)
            samples = row.get('samples', [])
            if samples:
                up_z = np.cos([s['roll'] for s in samples]) * np.cos([s['pitch'] for s in samples])
                maximum_body_tilt_deg = max(maximum_body_tilt_deg,
                    float(np.degrees(np.arccos(np.clip(up_z, -1., 1.))).max()))
                if np.any(up_z < 0.):
                    tilted_task_ids.append(task['task_id'])
        assert len(plans) == 20 and len(rows) == sum(p['found'] for p in plans)
        assert all(not p.get('exception_message') for p in plans)
        details[method] = dict(executed=len(rows),
            median_tracking_rmse_all_executions_m=median(rows, 'tracking_rmse_m'),
            median_execution_wall_time_all_executions_s=median(rows, 'wall_time_s'),
            max_abs_roll_rad=max((r['max_abs_roll_rad'] for r in rows), default=None),
            max_abs_pitch_rad=max((r['max_abs_pitch_rad'] for r in rows), default=None),
            body_tilt_over_90deg_tasks=tilted_task_ids,
            body_tilt_over_90deg_count=len(tilted_task_ids),
            maximum_body_tilt_deg=maximum_body_tilt_deg,
            collision_rate=None, collision_metric='not_measured',
            statuses={status:sum(r['status']==status for r in rows)
                      for status in sorted({r['status'] for r in rows})})
    summary['additional_measured_metrics'] = details
    summary['complete'] = True
    previous_completion = RUN / 'completion.json'
    summary['completed_local'] = (json.loads(previous_completion.read_text())['completed_local']
        if previous_completion.exists() else datetime.now().isoformat())
    summary['report_updated_local'] = datetime.now().isoformat()
    (RUN / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    names = {'path_meanflow':'Path MeanFlow（本轮Stage 2）', 'uneven_planner':'Uneven Planner',
             't_hybrid_astar':'T-Hybrid A*', 'neural_astar':'Neural A*'}
    methods = manifest['methods']
    by_method = {row['method']:row for row in summary['methods']}
    lines = ['# CAP闭环：固定20组初步仿真实验', '',
        '同一map_my地形、同一已通过起点放置验证的20组任务、同一CAP控制器和原Scout模型。',
        '每种方法每任务一次全局规划；无解仍在20组分母中。所有任务要求终点位置误差≤0.35m且朝向误差≤0.35rad，并要求move_base返回成功。',
        '初始60s超时样本作为正常失败保留；不根据结果筛掉任务或调整控制器。', '',
        '| 指标 | '+' | '.join(names[m] for m in methods)+' |',
        '| --- | '+' | '.join('---:' for _ in methods)+' |']
    specs = [('规划找到路径','planning_found','count'),('全流程成功率 /20','execution_success_rate_all_tasks','rate'),
             ('有路径后的成功率','execution_success_rate_given_path','rate'),
             ('终点位置通过率 /20','endpoint_position_pass_rate_all_tasks','rate'),
             ('终点朝向通过率 /20','endpoint_yaw_pass_rate_all_tasks','rate'),
             ('执行超时数','execution_timeouts','count'),
             ('全局规划中位时间 ms','median_primary_planning_time_s','ms'),
             ('成功导航中位时间 s','median_execution_time_s','float'),
             ('终点位置误差中位数 m','median_endpoint_error_m','float'),
             ('终点朝向误差中位数 rad','median_endpoint_yaw_error_rad','float')]
    for label,key,kind in specs:
        values=[]
        for method in methods:
            value=by_method[method][key]
            values.append('—' if value is None else
                f'{100*value:.1f}%' if kind=='rate' else f'{1000*value:.2f}' if kind=='ms' else
                str(value) if kind=='count' else f'{value:.3f}')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    lines.append('| 执行样本跟踪RMSE中位数 m | '+' | '.join(
        '—' if details[m]['median_tracking_rmse_all_executions_m'] is None else
        f'{details[m]["median_tracking_rmse_all_executions_m"]:.3f}' for m in methods)+' |')
    lines.append('| 曾出现车身倾角>90°（任务/已执行） | '+' | '.join(
        f'{details[m]["body_tilt_over_90deg_count"]}/{details[m]["executed"]}' for m in methods)+' |')
    lines += ['', '闭环成功率分母固定为20；条件成功率分母是对应方法实际找到路径的任务数。',
        '成功导航时间和实际/参考长度比只统计成功执行；终点误差及额外跟踪RMSE统计全部有执行记录的任务，包括失败。',
        '规划时间不包含地图构建；Uneven Planner包含Kino A*、初值和ALM优化。第一次模型/地图准备的wall time另存各planning JSON。',
        'CAP维持已有控制参数（含max_vel_theta=0.1rad/s及原内部速度策略），本轮未按结果调参；车体、质量、摩擦、轮距和驱动插件不修改。',
        '启动修正仅为run-local launch中的TF位姿Python relay选择系统ROS Python。实际加载库及地形输入见controller_preflight.json。',
        '本轮没有可靠接触事件日志，碰撞率标为未测；不把跟踪偏差或超时当成碰撞。',
        '附加姿态诊断由执行期间roll/pitch事后计算：cos(roll)×cos(pitch)<0，表示车体上方向与世界竖直方向的夹角超过90°；不改变成功判定，也不当作碰撞率。',
        '旧20组、上一轮100个forest离线任务和本轮20组的统计口径分开。本结果为初步仿真诊断，未访问protected final。']
    (RUN / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    (RUN / 'completion.json').write_text(json.dumps(dict(complete=True,
        completed_local=summary['completed_local'],tasks=20,methods=methods,
        successful_runs={m:by_method[m]['execution_success'] for m in methods},
        executed_runs=sum(d['executed'] for d in details.values()),
        infrastructure_failures_remaining=0,protected_final_access=False),indent=2)+'\n')
    print(RUN / 'REPORT.md')


if __name__ == '__main__':
    main()
