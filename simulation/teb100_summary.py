"""Task-level statistics for the frozen four-method, repeated TEB experiment."""
import csv
import json
import math
from datetime import datetime

import numpy as np

from simulation.run_teb100_20261103 import RUN, METHODS, SEED, write

NAMES = dict(path_meanflow='Boundary-Constrained Path MeanFlow',
    uneven_planner='Uneven Planner', t_hybrid_astar='T-Hybrid A*', neural_astar='Neural A*')


def task_bootstrap_interval(values, seed=SEED):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(5000, len(values)))
    estimates = values[draws].mean(axis=1)
    return np.quantile(estimates, [.025, .975]).tolist()


def median(rows, field):
    values = [float(r[field]) for r in rows if r.get(field) is not None and np.isfinite(r[field])]
    return float(np.median(values)) if values else None


def repeated_success(plans, executions, repeats=3):
    """Keep no-path tasks in the denominator; missing replays are incomplete work."""
    matrix = np.zeros((len(plans), repeats), dtype=float)
    for index, plan in enumerate(plans):
        if not plan.get('found') or not plan.get('path'):
            continue
        for replay in range(repeats):
            row = executions[index][replay]
            if row is None or row['status'] == 'infrastructure_failure':
                raise ValueError('Missing or infrastructure-failed replay cannot be scored as completed')
            matrix[index, replay] = row['status'] == 'succeeded'
    return matrix


def main():
    manifest = json.loads((RUN/'manifest.json').read_text())
    offline = json.loads((RUN/'offline_comparison.json').read_text())
    total = len(manifest['tasks']); summaries = {}; matrices = {}; task_rows = []
    for method in METHODS:
        plans = []; executions = []
        for spec in manifest['tasks']:
            tid = spec['task_id']
            plans.append(json.loads((RUN/'plans'/method/f'task_{tid:03d}.json').read_text()))
            per_task = []
            for replay in range(3):
                file = RUN/f'executions/repeat_{replay}'/method/f'task_{tid:03d}.json'
                per_task.append(json.loads(file.read_text()) if file.exists() else None)
            executions.append(per_task)
        matrix = repeated_success(plans, executions)
        matrices[method] = matrix
        found = sum(bool(p.get('found') and p.get('path')) for p in plans)
        rows = [r for rr in executions for r in rr if r is not None]
        successes = [r for r in rows if r['status']=='succeeded']
        per_task_rate = matrix.mean(axis=1)
        summary = dict(display_name=NAMES[method], tasks=total, replays_per_task=3,
            planning_found=found, planning_found_rate=found/total, navigation_replays=len(rows),
            success_count=int(matrix.sum()), success_rate_all_tasks=float(matrix.mean()),
            success_rate_given_path=float(matrix.sum()/(3*found)) if found else None,
            success_rate95ci=task_bootstrap_interval(per_task_rate),
            per_replay_success_rate=matrix.mean(axis=0).tolist(),
            task_success_count_histogram={str(k):int((matrix.sum(axis=1)==k).sum()) for k in range(4)},
            inconsistent_execution_tasks=int(((per_task_rate>0)&(per_task_rate<1)).sum()),
            endpoint_position_pass_rate_all_tasks=sum(r.get('endpoint_position_pass',False) for r in rows)/(total*3),
            endpoint_yaw_pass_rate_all_tasks=sum(r.get('endpoint_yaw_pass',False) for r in rows)/(total*3),
            timeout_count=sum(r.get('timed_out',False) for r in rows),
            no_path_task_replays=(total-found)*3,
            body_tilt_over90deg_count=sum(max(r['max_abs_roll_rad'],r['max_abs_pitch_rad'])>math.pi/2 for r in rows),
            collision_rate=None, collision_metric='not measured',
            median_planner_compute_time_s=median([dict(time=p.get('planner_compute_time_s',p.get('planning_wall_time_s'))) for p in plans],'time'),
            median_map_setup_time_s=median(plans,'map_setup_time_s'),
            median_planning_wall_time_s=median(plans,'planning_wall_time_s'),
            median_tracking_rmse_all_executions_m=median(rows,'tracking_rmse_m'),
            median_successful_navigation_simulation_s=median(successes,'simulation_time_s'),
            offline=offline['methods'][method])
        summaries[method] = summary
        for index, spec in enumerate(manifest['tasks']):
            task_rows.append(dict(task_id=spec['task_id'], candidate_task_id=spec['candidate_task_id'],
                method=method, found=bool(plans[index].get('found') and plans[index].get('path')),
                success_count=int(matrix[index].sum()),
                replay0=executions[index][0]['status'] if executions[index][0] else 'no_path',
                replay1=executions[index][1]['status'] if executions[index][1] else 'no_path',
                replay2=executions[index][2]['status'] if executions[index][2] else 'no_path'))
    paired = {}
    for method in METHODS[1:]:
        difference = matrices['path_meanflow'].mean(axis=1)-matrices[method].mean(axis=1)
        paired[method] = dict(mean_success_rate_difference=float(difference.mean()),
            confidence_interval95=task_bootstrap_interval(difference),
            definition='MPT minus baseline; bootstrap paired task means over100 tasks')
    result = dict(complete=True, evidence_label='paired_simulation_diagnostic_not_formal_final_evidence',
        independent_task_count=total, methods=summaries, paired_MPT_minus_baseline=paired,
        task_level_confidence_intervals='5000 paired task bootstrap samples; repeats are not independent tasks',
        offline_checker=offline['checker'], map_scope='same existing map; not unseen-map generalization')
    write(RUN/'comparison.json', result)
    with (RUN/'per_task_results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(task_rows[0])); writer.writeheader(); writer.writerows(task_rows)
    lines = ['# 原版TEB：100任务、四方法、三次固定路径回放','',
        '两个隔离仿真实例；原固定8+8秒等待、60秒导航预算、位置0.35m与朝向0.35rad验收。',
        '全部方法使用同一冻结任务列表。规划失败保留在分母；每条路径只生成一次，执行3次。',
        '同一张现有地图上的任务扩展；结果属于仿真诊断，不代表未见地图泛化或正式最终测试。','',
        '| 指标 | '+' | '.join(NAMES[m] for m in METHODS)+' |', '| --- | ---: | ---: | ---: | ---: |']
    fields = [('生成率','planning_found_rate','rate'),('执行成功率（全任务）','success_rate_all_tasks','rate'),
        ('有路径时执行成功率','success_rate_given_path','rate'),('终点位置通过率','endpoint_position_pass_rate_all_tasks','rate'),
        ('终点朝向通过率','endpoint_yaw_pass_rate_all_tasks','rate'),('重复执行成败不一致任务数','inconsistent_execution_tasks','count'),
        ('超时次数','timeout_count','count'),('完整规划计算时间中位数s（不含建图）','median_planner_compute_time_s','number'),
        ('地图准备中位数s','median_map_setup_time_s','number'),('全部执行跟踪RMSE中位数m','median_tracking_rmse_all_executions_m','number'),
        ('成功执行导航时间中位数s','median_successful_navigation_simulation_s','number'),('侧倾/俯仰超90度次数','body_tilt_over90deg_count','count')]
    for label,key,fmt in fields:
        values = [summaries[m][key] for m in METHODS]
        cells = ['未报告' if v is None else f'{v:.1%}' if fmt=='rate' else str(v) if fmt=='count' else f'{v:.4f}' for v in values]
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines.append('| 全任务成功率95%区间 | '+' | '.join(f'{summaries[m]["success_rate95ci"][0]:.1%}–{summaries[m]["success_rate95ci"][1]:.1%}' for m in METHODS)+' |')
    for label,key in [('禁区通过率','forbidden_ok_rate'),('稳定性通过率','stability_ok_rate'),
        ('曲率≤1.6通过率','curvature_ok_rate_1p6'),('曲率≤2.1通过率','curvature_ok_rate_2p1'),
        ('联合通过率@1.6（含端点朝向）','joint_ok_rate_1p6'),('联合通过率@2.1（含端点朝向）','joint_ok_rate_2p1')]:
        lines.append('| 离线'+label+' | '+' | '.join(f'{summaries[m]["offline"][key]:.1%}' for m in METHODS)+' |')
    lines += ['', '离线指标对实际保存路径统一使用200点XY差分曲率，与训练1001点解析曲率审计不同；失败规划同样留在100任务分母。',
        '没有直接记录真实碰撞，禁区通过率与姿态超90度均不能替代碰撞率。',
        '完整逐任务三次结果见per_task_results.csv，配对差值及置信区间见comparison.json。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(RUN/'completion.json', dict(complete=True, completed_local=datetime.now().astimezone().isoformat(),
        independent_tasks=total, navigation_replays=sum(s['navigation_replays'] for s in summaries.values()),
        no_path_task_replays=sum(s['no_path_task_replays'] for s in summaries.values())))


if __name__ == '__main__':
    main()
