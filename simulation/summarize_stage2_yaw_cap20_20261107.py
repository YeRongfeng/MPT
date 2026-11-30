"""Summarize all twenty attempts per model, retaining ordinary failures."""
import json
import math
import statistics
from pathlib import Path

from simulation.preliminary_batch import summarize_batch

RUN=Path('/tmp/mpt_stage2_yaw_cap20_20261107')
REPORT=Path('/home/sdu/MPT/simulation/diagnostics/stage2_yaw_cap20_20261107')


def main():
    summaries={}
    details={}
    for version in ['old','new']:
        summary=summarize_batch(RUN/version/'manifest.json',plans_dir=RUN/version/'plans',executions_dir=RUN/version/'executions')
        summaries[version]=summary['methods'][0]
        details[version]=[]
        for task in json.loads((RUN/version/'manifest.json').read_text())['tasks']:
            path=RUN/version/'executions/path_meanflow'/f'task_{task["task_id"]:03d}.json'
            if path.exists():
                data=json.loads(path.read_text())
                record={k:v for k,v in data.items() if k!='samples'}
                tilts=[math.acos(max(-1.,min(1.,math.cos(s['roll'])*math.cos(s['pitch']))))
                       for s in data.get('samples',[]) if 'roll' in s and 'pitch' in s]
                record['maximum_body_tilt_deg']=math.degrees(max(tilts)) if tilts else None
                details[version].append(record)
        rmses=[d['tracking_rmse_m'] for d in details[version] if d.get('tracking_rmse_m') is not None]
        summaries[version]['median_tracking_rmse_all_executions_m']=statistics.median(rmses) if rmses else None
        summaries[version]['body_tilt_over_90deg_count']=sum(
            d.get('maximum_body_tilt_deg') is not None and d['maximum_body_tilt_deg']>90 for d in details[version])
        (REPORT/(version+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
    comparison=dict(evidence_label='paired_cap20_diagnostic_not_final',task_count=20,
        summary=summaries,task_details=details,denominator='all20 frozen tasks for each model',
        same_controller_and_parameters=True,ordinary_failures_retried=False,
        source_seed=20260831,protected_final_access=False)
    (REPORT/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    keys=[('路径生成率','planning_found_rate','rate'),('导航成功率（全部20任务）','execution_success_rate_all_tasks','rate'),
        ('成功次数','execution_success','count'),('终点位置误差中位数m','median_endpoint_error_m','value'),
        ('终点朝向误差中位数rad','median_endpoint_yaw_error_rad','value'),
        ('成功执行时间中位数s','median_execution_time_s','value'),('成功执行跟踪RMSE中位数m','median_tracking_rmse_m','value')]
    keys += [('全部执行跟踪RMSE中位数m','median_tracking_rmse_all_executions_m','value'),
             ('导航超时次数','execution_timeouts','count'),('车身倾角超过90度的次数','body_tilt_over_90deg_count','count')]
    lines=['# 新旧 Stage 2 最佳模型 CAP20 配对仿真','',
        '沿用旧20任务、相同地图/车辆/CAP参数、每任务新旧版本顺序交替。单次回放初步诊断，非最终论文证据。',
        '成功要求60s内满足位置0.35m、朝向0.35rad；普通失败不按结果重试。','',
        '|指标|旧最佳|新最佳|','|---|---:|---:|']
    for label,key,kind in keys:
        values=[]
        for version in ['old','new']:
            value=summaries[version].get(key)
            values.append('未提供' if value is None else f'{value*100:.1f}%' if kind=='rate' else str(value) if kind=='count' else f'{value:.3f}')
        lines.append('|'+label+'|'+'|'.join(values)+'|')
    lines+=['','CAP保留本次开始时现有库与旧参数，未合入诊断分支的速度命令修复；此结果只描述这一固定后端。',
        '本轮含新旧模型各20次当下重放，未直接把历史执行当作控制组。详细JSON见comparison.json；原始轨迹日志位于/tmp/mpt_stage2_yaw_cap20_20261107。']
    (REPORT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    main()
