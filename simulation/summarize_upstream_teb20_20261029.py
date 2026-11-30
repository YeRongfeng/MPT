"""Compare the completed upstream TEB replay to saved CAP outcomes."""
import json
from datetime import datetime
from pathlib import Path

from simulation.summarize_paired_old20_20261029 import metrics

RUN = Path('/home/sdu/MPT/simulation/ros_ws/runtime/upstream_teb20_20261029')


def main():
    manifest = json.loads((RUN/'manifest.json').read_text())
    cap = RUN.parent/'paired_old20_replay_20261029'
    sources = {'CAP_previous':cap/'executions/mpt_previous',
               'CAP_current':cap/'executions/mpt_current',
               'TEB_previous':RUN/'executions/mpt_previous',
               'TEB_current':RUN/'executions/mpt_current'}
    rows = {label:[json.loads((directory/f'task_{t["task_id"]:03d}.json').read_text())
                   for t in manifest['tasks']] for label,directory in sources.items()}
    assert len(manifest['tasks'])==20
    assert all(row['status']!='infrastructure_failure' for group in rows.values() for row in group)
    results = {label:metrics(group) for label,group in rows.items()}
    for label,group in rows.items():
        results[label]['controller_reported_success'] = sum(row['move_base_succeeded'] for row in group)
        results[label]['low_speed_success'] = sum(row['status']=='succeeded'
            and abs(row['final']['linear_x'])<=.1 and abs(row['final']['angular_z'])<=.1
            for row in group)
    paired = [dict(task_id=task['task_id'],**{label:group[i]['status'] for label,group in rows.items()})
              for i,task in enumerate(manifest['tasks'])]
    completion_path = RUN/'completion.json'
    completed_local = (json.loads(completion_path.read_text())['completed_local']
                       if completion_path.exists() else datetime.now().isoformat())
    summary = dict(complete=True,completed_local=completed_local,
        report_updated_local=datetime.now().isoformat(),
        evidence_label='simulation_preliminary_controller_swap_diagnostic_not_formal_evidence',
        metrics=results,per_task_outcomes=paired,task_count=20,executions=40,
        controller='system unmodified TEB0.9.1',new_inference=0,
        limitations=['common legacy controller parameters retained; no per-controller tuning',
                     'CAP outcomes are from a separate completed run; microscopic physics state differs',
                     'global_plan_viapoint_sep=-1; no explicit via-point adherence term',
                     'collision metric not measured'],protected_final_access=False)
    (RUN/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    names=['旧版MPT + CAP','新版MPT + CAP','旧版MPT + 传统TEB','新版MPT + 传统TEB']
    lines=['# 固定20组：传统TEB与CAP控制器替换对照','',
        '相同地图、车辆、旧20组任务、旧/新版各20条固定参考路径、复位与60s预算。',
        '位置0.35m、朝向0.35rad，且move_base成功；未按结果修改配置或重试普通失败。',
        '仅将CAP换为系统TEB0.9.1；公共参数不调优，实际加载库与参数差异见controller_preflight.json。', '',
        '| 指标 | '+' | '.join(names)+' |','| --- | '+' | '.join('---:' for _ in names)+' |']
    specs=[('闭环成功','success','count'),
           ('导航器返回成功','controller_reported_success','count'),
           ('成功且终点低速（附加诊断）','low_speed_success','count'),
           ('终点位置通过','position_pass','count'),
           ('终点朝向通过','yaw_pass','count'),('导航超时','timeouts','integer'),
           ('终点位置误差中位数 m','endpoint_error_m','float'),
           ('终点朝向误差中位数 rad','endpoint_yaw_error_rad','float'),
           ('全部执行跟踪RMSE中位数 m','tracking_rmse_m','float'),
           ('成功导航时间中位数 s','successful_navigation_time_s','float'),
           ('车身倾角曾超过90°的组数','body_tilt_over_90deg','integer')]
    for label,key,kind in specs:
        values=[]
        for source in sources:
            value=results[source][key]
            values.append('—' if value is None else f'{value}/20 ({value/20:.0%})' if kind=='count'
                          else str(value) if kind=='integer' else f'{value:.3f}')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    lines += ['',
        '两版均为20/20有保存路径。本轮回放参考路径，不重新测全局规划耗时。',
        '误差和RMSE覆盖全部执行，导航时间仅统计各自成功子集，不能直接解释成速度提升。',
        'CAP结果来自同日已完成的配对实验，不是逐位相同的物理状态；此表是控制器替换诊断。',
        '保留legacy公共参数，包括global_plan_viapoint_sep=-1、max_vel_theta=0.1、原轮距驱动配置。',
        '原版TEB没有CAP地形角度惩罚或其速度覆盖逻辑。未宣称此配置为传统TEB的最佳配置或完整公平基准。',
        '系统原版为0.9.1，配置接口与CAP分支不同；缺少trans_stopped_vel等字段，差异完整记录在预检文件。',
        '附加低速成功要求原成功且终点|linear_x|≤0.1m/s、|angular_z|≤0.1rad/s，对四列统一事后计算，不替换预定主成功指标。',
        '新版+TEB的task2返回Goal reached，但最终位置误差0.354490m，略超0.35m；按统一外部验收记失败，因此导航器成功14条、闭环验收成功13条。',
        '碰撞率未测；倾角>90°是姿态采样诊断，不是碰撞率。', '',
        '| task | '+' | '.join(names)+' |','| --- | '+' | '.join('---' for _ in names)+' |']
    for row in paired:
        lines.append('| '+str(row['task_id'])+' | '+' | '.join(
            '成功' if row[label]=='succeeded' else '失败' for label in sources)+' |')
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (RUN/'completion.json').write_text(json.dumps(dict(complete=True,
        completed_local=summary['completed_local'],executions=40,infrastructure_failures=0,
        successes={label:results[label]['success'] for label in ['TEB_previous','TEB_current']}),indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)


if __name__ == '__main__':
    main()
