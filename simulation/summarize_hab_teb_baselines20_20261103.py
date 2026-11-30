"""Uniform original-TEB comparison, reusing current MPT and saved global paths."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from simulation.preliminary_batch import summarize_batch
from simulation.summarize_current_cap20 import median

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb_baselines20_20261103'
OURS = RUN.parent/'forest_hab_15_9_9p1_teb20_20261102'
BASE = RUN.parent/'forest_stage2_cap20_20261028'
OUR_CAP = RUN.parent/'forest_hab_15_9_9p1_cap20_20261102'


def main():
    manifest = json.loads((RUN/'manifest.json').read_text())
    tasks = manifest['tasks']
    assert tasks == json.loads((OURS/'manifest.json').read_text())['tasks']
    assert tasks == json.loads((BASE/'manifest.json').read_text())['tasks'] and len(tasks) == 20
    preflight = json.loads((RUN/'controller_preflight.json').read_text())
    assert preflight['preflight_passed']
    assert preflight['loaded_planner_libraries'] == ['/opt/ros/noetic/lib/libteb_local_planner.so']
    base_summary = summarize_batch(RUN/'manifest.json', plans_dir=RUN/'plans',
                                   executions_dir=RUN/'executions')
    our_summary = summarize_batch(OURS/'manifest.json', plans_dir=OURS/'plans',
                                  executions_dir=OURS/'executions')
    methods = {'path_meanflow': our_summary['methods'][0],
               **{r['method']:r for r in base_summary['methods']}}
    details = {};paired = {}
    for method, metrics in methods.items():
        directory = OURS if method == 'path_meanflow' else RUN
        cap_directory = OUR_CAP if method == 'path_meanflow' else BASE
        rows=[];outcomes=[];tilted=[];cap_success=0
        for task in tasks:
            filename=f'task_{task["task_id"]:03d}.json'
            plan=json.loads((directory/'plans'/method/filename).read_text())
            if method != 'path_meanflow':
                assert (directory/'plans'/method/filename).read_bytes() == (BASE/'plans'/method/filename).read_bytes()
            cap_file=cap_directory/'executions'/method/filename
            cap_row=json.loads(cap_file.read_text()) if cap_file.exists() else None
            cap_success += bool(cap_row and cap_row['status']=='succeeded')
            if plan['found']:
                row=json.loads((directory/'executions'/method/filename).read_text())
                assert row['status'] != 'infrastructure_failure'
                rows.append(row)
                if any(np.cos(s['roll'])*np.cos(s['pitch']) < 0 for s in row.get('samples', [])):
                    tilted.append(task['task_id'])
                status=row['status']
            else:
                status='skipped_no_path'
            outcomes.append(dict(task_id=task['task_id'],TEB=status,
                CAP=cap_row['status'] if cap_row else 'skipped_no_path'))
        assert len(rows) == metrics['planning_found']
        metrics['execution_other_failures'] = sum(r['status'] != 'succeeded'
            and not r.get('timed_out', False) for r in rows)
        successful=[r for r in rows if r['status']=='succeeded']
        details[method]=dict(executed=len(rows),body_tilt_over_90deg_count=len(tilted),
            body_tilt_over_90deg_tasks=tilted,
            median_tracking_rmse_all_executions_m=median(rows,'tracking_rmse_m'),
            median_successful_navigation_sim_time_s=median(successful,'simulation_time_s'),
            CAP_successes=cap_success,
            TEB_only_successes=sum(r['TEB']=='succeeded' and r['CAP']!='succeeded' for r in outcomes),
            CAP_only_successes=sum(r['CAP']=='succeeded' and r['TEB']!='succeeded' for r in outcomes),
            collision_rate=None,collision_metric='not_measured')
        paired[method]=outcomes
    summary=dict(complete=True,completed_local=datetime.now().astimezone().isoformat(),
        evidence_label='simulation_preliminary_original_TEB_baseline_comparison_not_formal_evidence',
        methods=methods,additional_measured_metrics=details,per_task_outcomes=paired,
        current_mpt_reference=str(OURS),baseline_plans_reference=str(BASE),
        new_executions=sum(details[m]['executed'] for m in manifest['methods']),
        new_inference=0,controller='system TEB0.9.1',tasks=tasks,protected_final_access=False)
    (RUN/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    base_summary.update(complete=True,completed_local=summary['completed_local'])
    (RUN/'summary.json').write_text(json.dumps(base_summary,indent=2)+'\n')
    names={'path_meanflow':'Path MeanFlow（本轮Stage 2）','uneven_planner':'Uneven Planner',
           't_hybrid_astar':'T-Hybrid A*','neural_astar':'Neural A*'}
    lines=['# 固定20组：统一原版TEB的baseline仿真比较','',
        '复用本轮MPT已完成的原版TEB20组结果；其他baseline回放原CAP实验保存的全局路径。',
        '相同20组起终点与朝向、map_my、冻结车辆URDF、公共参数、初始出生和复位规则。',
        '全部使用系统TEB0.9.1；60秒预算；成功要求导航器返回成功且位置≤0.35m、朝向≤0.35rad。',
        '不重新规划或筛任务，普通失败不重试；各方法的全流程指标分母均为20。','',
        '| 指标 | '+' | '.join(names[k] for k in methods)+' |',
        '| --- | '+' | '.join('---:' for _ in methods)+' |']
    specs=[('找到路径','planning_found','count'),
        ('全流程成功率','execution_success_rate_all_tasks','rate'),
        ('有路径后的成功率','execution_success_rate_given_path','rate'),
        ('终点位置通过率','endpoint_position_pass_rate_all_tasks','rate'),
        ('终点朝向通过率','endpoint_yaw_pass_rate_all_tasks','rate'),
        ('执行超时数','execution_timeouts','count'),
        ('其他执行失败数','execution_other_failures','count'),
        ('保存路径的全局规划中位耗时ms','median_primary_planning_time_s','ms'),
        ('已执行终点位置误差中位数m','median_endpoint_error_m','float'),
        ('已执行终点朝向误差中位数rad','median_endpoint_yaw_error_rad','float')]
    for label,key,kind in specs:
        values=[]
        for r in methods.values():
            x=r[key]
            values.append('—' if x is None else f'{100*x:.1f}%' if kind=='rate'
                else f'{1000*x:.2f}' if kind=='ms' else str(x) if kind=='count' else f'{x:.3f}')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    for label,key in [('已执行全部任务跟踪RMSE中位数m','median_tracking_rmse_all_executions_m'),
                      ('成功导航模拟时间中位数s','median_successful_navigation_sim_time_s')]:
        lines.append('| '+label+' | '+' | '.join('—' if details[k][key] is None else
            f'{details[k][key]:.3f}' for k in methods)+' |')
    lines += ['| 倾角曾超过90°（任务数/执行数） | '+' | '.join(
        f'{details[k]["body_tilt_over_90deg_count"]}/{details[k]["executed"]}' for k in methods)+' |','',
        '| 同一批路径的闭环成功数 | '+' | '.join(names[k] for k in methods)+' |',
        '| --- | '+' | '.join('---:' for _ in methods)+' |',
        '| CAP历史执行 | '+' | '.join(f'{details[k]["CAP_successes"]}/20' for k in methods)+' |',
        '| 原版TEB执行 | '+' | '.join(f'{methods[k]["execution_success"]}/20' for k in methods)+' |','',
        '全局规划耗时复用生成这些路径时的记录，本轮没有重新测量；不含地图构建，Uneven包含搜索、初值构造和优化。',
        '位置/朝向误差与RMSE覆盖各自全部已执行任务，成功导航时间只覆盖各自成功子集。',
        '全部控制器使用已冻结公共参数，未按结果分别调参；原版TEB不支持的字段见controller_preflight.json。',
        'MPT与baseline执行于不同轮次，宏观配置相同但不保证微观物理状态逐位一致。本结果是20组初步诊断。',
        '碰撞率未测，倾角超过90°不是碰撞率。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (RUN/'completion.json').write_text(json.dumps(dict(complete=True,
        completed_local=summary['completed_local'],tasks_per_method=20,new_executions=summary['new_executions'],
        reused_mpt_executions=20,new_inference=0,infrastructure_failures=0,
        successes={k:r['execution_success'] for k,r in methods.items()},protected_final_access=False),indent=2)+'\n')
    print(RUN/'REPORT.md',flush=True)


if __name__=='__main__':
    main()
