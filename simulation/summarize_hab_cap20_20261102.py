"""Latest Stage-2 CAP20 execution versus the saved, identical-task baselines."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from simulation.preliminary_batch import summarize_batch
from simulation.summarize_current_cap20 import median

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'simulation/ros_ws/runtime/forest_hab_15_9_9p1_cap20_20261102'
BASELINE = RUN.parent/'forest_stage2_cap20_20261028'


def main():
    manifest = json.loads((RUN/'manifest.json').read_text())
    reference = json.loads((BASELINE/'manifest.json').read_text())
    assert manifest['tasks'] == reference['tasks'] and len(manifest['tasks']) == 20
    assert manifest['grid_cache'] == reference['grid_cache']
    preflight = json.loads((RUN/'controller_preflight.json').read_text())
    assert not preflight['parameter_differences_from_oct28']
    summary = summarize_batch(RUN/'manifest.json', plans_dir=RUN/'plans',
                              executions_dir=RUN/'executions')
    current = summary['methods'][0]
    rows = []
    for task in manifest['tasks']:
        filename = f'task_{task["task_id"]:03d}.json'
        plan = json.loads((RUN/'plans/path_meanflow'/filename).read_text())
        assert not plan.get('exception_message'), plan
        if plan['found']:
            row = json.loads((RUN/'executions/path_meanflow'/filename).read_text())
            assert row['status'] != 'infrastructure_failure'
            rows.append(dict(row, task_id=task['task_id']))
    assert len(rows) == current['planning_found']
    tilted = []
    for row in rows:
        if any(np.cos(s['roll'])*np.cos(s['pitch']) < 0 for s in row.get('samples', [])):
            tilted.append(row['task_id'])
    current_details = dict(executed=len(rows),
        median_tracking_rmse_all_executions_m=median(rows, 'tracking_rmse_m'),
        body_tilt_over_90deg_count=len(tilted), body_tilt_over_90deg_tasks=tilted,
        collision_rate=None, collision_metric='not_measured')
    summary.update(complete=True, completed_local=datetime.now().astimezone().isoformat(),
        additional_measured_metrics={'path_meanflow': current_details})
    (RUN/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    old = json.loads((BASELINE/'summary.json').read_text())
    old_methods = {r['method']:r for r in old['methods']}
    methods = {'path_meanflow_previous': old_methods['path_meanflow'],
               'path_meanflow_current': current,
               **{m:old_methods[m] for m in ['uneven_planner', 't_hybrid_astar', 'neural_astar']}}
    details = {'path_meanflow_previous': old['additional_measured_metrics']['path_meanflow'],
               'path_meanflow_current': current_details,
               **{m:old['additional_measured_metrics'][m]
                  for m in ['uneven_planner', 't_hybrid_astar', 'neural_astar']}}
    names = {'path_meanflow_previous':'Path MeanFlow（10月28日）',
             'path_meanflow_current':'Path MeanFlow（本轮）', 'uneven_planner':'Uneven Planner',
             't_hybrid_astar':'T-Hybrid A*', 'neural_astar':'Neural A*'}
    comparison = dict(evidence_label=summary['evidence_label'], methods=methods,
        additional_measured_metrics=details, baseline_reference=str(BASELINE),
        current_run=str(RUN), tasks=manifest['tasks'], new_executions=len(rows),
        external_baselines_reexecuted=False, controller='CAP',
        same_controller_parameters=True, same_robot_URDF=True, protected_final_access=False)
    (RUN/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    lines = ['# 最新15:9:9.1模型：CAP固定20组仿真比较', '',
        '仅重新执行本轮Stage 2 best；10月28日MPT与外部baseline结果直接复用。',
        '相同map_my地图、20组起终点与朝向、CAP参数、车辆URDF、复位规则和60秒预算。',
        '成功要求move_base成功且位置误差≤0.35m、朝向误差≤0.35rad。所有任务保留在20组分母中。', '',
        '| 指标 | '+' | '.join(names[k] for k in methods)+' |',
        '| --- | '+' | '.join('---:' for _ in methods)+' |']
    specs = [('找到路径','planning_found','count'),
        ('全流程成功率','execution_success_rate_all_tasks','rate'),
        ('有路径后的成功率','execution_success_rate_given_path','rate'),
        ('终点位置通过率','endpoint_position_pass_rate_all_tasks','rate'),
        ('终点朝向通过率','endpoint_yaw_pass_rate_all_tasks','rate'),
        ('执行超时数','execution_timeouts','count'),
        ('全局规划中位耗时ms','median_primary_planning_time_s','ms'),
        ('成功导航中位耗时s','median_execution_time_s','float'),
        ('全部执行终点位置误差中位数m','median_endpoint_error_m','float'),
        ('全部执行终点朝向误差中位数rad','median_endpoint_yaw_error_rad','float')]
    for label, key, kind in specs:
        values=[]
        for r in methods.values():
            x=r[key]
            values.append('—' if x is None else f'{100*x:.1f}%' if kind=='rate'
                          else f'{1000*x:.2f}' if kind=='ms' else str(x) if kind=='count'
                          else f'{x:.3f}')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    lines += ['| 全部执行跟踪RMSE中位数m | '+' | '.join(
        '—' if details[k]['median_tracking_rmse_all_executions_m'] is None else
        f'{details[k]["median_tracking_rmse_all_executions_m"]:.3f}' for k in methods)+' |',
        '| 车身倾角曾超过90°的任务数 | '+' | '.join(
        str(details[k]['body_tilt_over_90deg_count']) for k in methods)+' |', '',
        '规划时间不含地图构建；成功导航时间只覆盖各自成功子集，不能据此推断速度提升。',
        'baseline复用历史执行，ODE微观状态不保证逐位相同；这是初步诊断，不是最终实验。',
        '本轮未调控制器、改车辆或按结果重试普通失败；模型版本同时包含数据、训练和参数变化，不能当作单独h/a/b消融。',
        '碰撞率未测；倾角超过90°不等同于碰撞。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (RUN/'completion.json').write_text(json.dumps(dict(complete=True,
        completed_local=summary['completed_local'],tasks=20,new_executions=len(rows),
        successes=current['execution_success'],infrastructure_failures=0,
        reused_baseline_reference=str(BASELINE),protected_final_access=False),indent=2)+'\n')
    print(RUN/'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
