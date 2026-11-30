"""Same saved paths under CAP and installed original TEB, current20 tasks."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from simulation.summarize_paired_old20_20261029 import metrics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'simulation/ros_ws/runtime/forest_hab_15_9_9p1_teb20_20261102'
CAP = RUN.parent/'forest_hab_15_9_9p1_cap20_20261102'


def main():
    manifest = json.loads((RUN/'manifest.json').read_text())
    reference = json.loads((CAP/'manifest.json').read_text())
    assert manifest['tasks'] == reference['tasks'] and len(manifest['tasks']) == 20
    preflight = json.loads((RUN/'controller_preflight.json').read_text())
    assert preflight['preflight_passed']
    outcomes = {}
    for label, directory in [('CAP', CAP), ('TEB', RUN)]:
        rows=[]
        for task in manifest['tasks']:
            filename=f'task_{task["task_id"]:03d}.json'
            assert (RUN/'plans/path_meanflow'/filename).read_bytes() == (CAP/'plans/path_meanflow'/filename).read_bytes()
            row=json.loads((directory/'executions/path_meanflow'/filename).read_text())
            assert row['status'] != 'infrastructure_failure'
            rows.append(row)
        outcomes[label]=rows
    result={label:metrics(rows) for label,rows in outcomes.items()}
    for label,rows in outcomes.items():
        result[label]['move_base_success']=sum(r['move_base_succeeded'] for r in rows)
        result[label]['low_speed_success']=sum(r['status']=='succeeded'
            and abs(r['final']['linear_x']) <= .1 and abs(r['final']['angular_z']) <= .1 for r in rows)
    paired=[dict(task_id=t['task_id'],**{k:rows[i]['status'] for k,rows in outcomes.items()})
            for i,t in enumerate(manifest['tasks'])]
    xy=[];yaw=[]
    for a,b in zip(outcomes['CAP'],outcomes['TEB']):
        xy.append(float(np.hypot(a['start']['x']-b['start']['x'],a['start']['y']-b['start']['y'])))
        delta=a['start']['yaw']-b['start']['yaw']
        yaw.append(float(abs(np.arctan2(np.sin(delta),np.cos(delta)))))
    summary=dict(complete=True,completed_local=datetime.now().astimezone().isoformat(),
        evidence_label='simulation_preliminary_controller_swap_diagnostic_not_formal_evidence',
        metrics=result,per_task_outcomes=paired,new_executions=20,new_inference=0,
        CAP_reference=str(CAP),current_run=str(RUN),
        actual_start_position_difference_max_m=max(xy),actual_start_yaw_difference_max_rad=max(yaw),
        TEB_only_successes=sum(r['TEB']=='succeeded' and r['CAP']!='succeeded' for r in paired),
        CAP_only_successes=sum(r['CAP']=='succeeded' and r['TEB']!='succeeded' for r in paired),
        common_parameters_retuned=False,collision_rate=None,protected_final_access=False)
    (RUN/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# 当前模型固定20组：CAP与原版TEB', '',
        '回放完全相同的20条已生成路径，仅替换执行器；CAP复用刚完成的20组结果。',
        '起终点与朝向、车辆URDF、地图、初始出生、复位方式、60秒预算与0.35m/0.35rad成功判据保持相同。',
        '原版为系统TEB0.9.1，实际加载/opt/ros/noetic/lib/libteb_local_planner.so；公共参数未调优。', '',
        '| 指标 | CAP | 原版TEB |','| --- | ---: | ---: |']
    specs=[('闭环成功','success','count'),('导航器返回成功','move_base_success','count'),
        ('终点位置通过','position_pass','count'),('终点朝向通过','yaw_pass','count'),
        ('超时数','timeouts','integer'),('终点位置误差中位数m','endpoint_error_m','float'),
        ('终点朝向误差中位数rad','endpoint_yaw_error_rad','float'),
        ('全部执行跟踪RMSE中位数m','tracking_rmse_m','float'),
        ('成功导航模拟时间中位数s','successful_navigation_time_s','float'),
        ('车身倾角曾超过90°的任务数','body_tilt_over_90deg','integer'),
        ('成功且终点低速（附加诊断）','low_speed_success','count')]
    for label,key,kind in specs:
        values=[]
        for r in result.values():
            x=r[key]
            values.append('—' if x is None else f'{x}/20（{x/20:.0%}）' if kind=='count'
                          else str(x) if kind=='integer' else f'{x:.3f}')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    lines += ['',f'仅TEB成功{summary["TEB_only_successes"]}组，仅CAP成功{summary["CAP_only_successes"]}组。',
        f'实际导航起点最大位置差{max(xy):.4f}m、最大朝向差{max(yaw):.4f}rad。',
        '低速诊断要求原成功且终点|linear_x|≤0.1m/s、|angular_z|≤0.1rad/s，不替换预定主指标。',
        '原版0.9.1不支持的字段、动态配置接口差异及插件选择在controller_preflight.json中逐项记录。',
        '成功导航时间仅统计各自成功子集。未重新推理或计全局规划时间；碰撞率未测。',
        '两轮微观物理状态不保证逐位相同；这是相同宏观配置下的初步控制器替换诊断，不代表原版TEB经过最佳调参。', '',
        '| task | CAP | 原版TEB |','| --- | --- | --- |']
    for r in paired:
        lines.append('| '+str(r['task_id'])+' | '+' | '.join('成功' if r[k]=='succeeded' else '失败' for k in outcomes)+' |')
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (RUN/'completion.json').write_text(json.dumps(dict(complete=True,
        completed_local=summary['completed_local'],tasks=20,new_executions=20,new_inference=0,
        successes=result['TEB']['success'],infrastructure_failures=0,protected_final_access=False),indent=2)+'\n')
    print(RUN/'REPORT.md',flush=True)


if __name__ == '__main__':
    main()
