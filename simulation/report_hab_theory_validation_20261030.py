"""Report frozen primary scores separately from replays and targeted repeats."""
import json
from pathlib import Path

import numpy as np

from simulation.validate_hab_theory_20261030 import OUT
from simulation.hab_operational_calibration_20261029 import write


def main():
    result=json.loads((OUT/'wrench_result.json').read_text())
    replay=json.loads((OUT/'existing_data_result.json').read_text())
    raw=json.loads((OUT/'wrench_validation/trials.json').read_text())
    repeats=json.loads((OUT/'wrench_validation/repeats36/trials.json').read_text())
    assert repeats['complete'] and len(repeats['trials'])==8
    primary=[r for r in raw['trials'] if r['stage']=='validation']
    by_heading={}
    for heading in [45.,135.,225.,315.]:
        original=[r for r in primary if r['angle_deg']==36. and r['heading_plane_deg']==heading]
        new=[r for r in repeats['trials'] if r['heading_plane_deg']==heading]
        assert len(original)==1 and len(new)==2
        all_rows=original+new
        by_heading[str(heading)]=dict(N=3,passed=sum(r['passed'] for r in all_rows),
            loaded_drift_m=[r['max_loaded_drift_m'] for r in all_rows],
            terminal_speed_mps=[r['terminal_speed_mps'] for r in all_rows])
    false_positives={}
    for name in ['original_15_8_15','theory_continuous']:
        rows=[r for r in primary if r['predictions'][name] and not r['passed']]
        false_positives[name]=[dict(trial_id=r['trial_id'],angle_deg=r['angle_deg'],heading_deg=r['heading_plane_deg'],
            drift_m=r['max_loaded_drift_m'],terminal_speed_mps=r['terminal_speed_mps'],
            tilt_deg=r['max_plane_relative_tilt_deg'],failure_reasons=r['failure_reasons']) for r in rows]
    decision=dict(theoretical_parameters_more_effective_under_frozen_primary_rule=False,
        production_replacement_supported=False,primary=result['metrics'],
        note='New rectangle TP21/FP3 vs original TP26/FP2; supplemental full-region replay TP31/FP3/FN0 does not change the primary decision.',
        targeted_repeats36=by_heading,primary_false_positives=false_positives,
        valid_measurements=dict(flat_preflight=4,primary=64,targeted_repeats=8),
        excluded_attempts=dict(attempt1_scored=0,attempt2_wrong_application_point=12),
        max_force_error_n=max(r['wrench_sum_force_residual_n'] for r in raw['trials']),
        max_moment_error_nm=max(r['wrench_sum_moment_residual_nm'] for r in raw['trials']),
        production_parameters_changed=False,training_started=False)
    write(OUT/'FINAL_DECISION.json',decision)
    names={'original_15_8_15':'原参数 15:8:15','previous_corrected_0131_0152':'上一候选 a=0.131/b=0.152',
           'theory_continuous':'理论矩形 a=0.132/b=0.123'}
    lines=['# 理论 h/a/b 的实际验证结果','',
        '**结论：这组三参数没有通过冻结的严格改善规则，不支持替换原15:8:15。**',
        '理论参数固定为h=0.2262438108m、前后有效半距a=0.132m、左右有效半距b=0.123m，未根据任何本轮结果调参。','',
        '## 主验证：64个新受控载荷工况','',
        '在不改变质量、惯性、碰撞、摩擦和驱动插件的情况下，使用真实Gazebo物理积分测试等效惯性载荷保持。惯性力按每个动态link的质量分别施加，合力为-m*a且附加质心力矩为零；纯力偶-M施加在base_link。',
        '20/28/32/36/40/44/48/52度坡面，各8个朝向，共64个；另4次平地载荷预检全部通过，不混入64的分母。2秒增加载荷，3秒保持。',
        '正类是实际通过载荷保持标准，预测正类是筛查放行：TP=放行且通过，TN=拒绝且失败，FP=放行但失败，FN=拒绝但通过。',
        '实际通过31次、失败33次。标准在测试前冻结：静置漂移<=5cm、静置速度<=0.03m/s；加载漂移<=10cm、yaw偏差<=10度、相对坡面倾角<=20度、末速度<=0.05m/s。未放宽阈值。','',
        '| 方法 | N | TP | TN | FP | FN | 准确率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key,name in names.items():
        m=result['metrics'][key]
        lines.append(f'| {name} | {m["N"]} | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} | {m["accuracy"]:.2%} |')
    lines+=['',
        '理论矩形相比原参数多1次FP、多5次FN，不能称为整体更有效。36-bin ESDF接入与直接连续矩形判定在这64个姿态上的结果相同，因此本轮差异不能归因于ESDF离散化。',
        '原参数2个FP为44度、0/180度，加载漂移超过0.75m并触发提前停止，末速度约0.60m/s。理论矩形排除了这两个严重持续滑移工况，但新增的3个FP为36度斜向姿态，漂移10.50–11.03cm，末速度0.025–0.036m/s，仍有低速漂移，不能说完全无滑移。',
        '本轮没有姿态失稳失败，主要验证的是载荷下的滑移与保持能力，不能借此估计倾覆检出率。','',
        '## 定向重复性诊断：不改变原64组指标','',
        '在看到36度四个斜向工况接近10cm阈值后，每个姿态追加2次同参数、同载荷、同阈值测量。该选择为定向诊断，不是新的独立验收，也不与原64组混合计算指标。','',
        '| 朝向 | 原测漂移/cm | 复测1/cm | 复测2/cm | 三次通过数 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for heading,d in by_heading.items():
        values=[100*x for x in d['loaded_drift_m']]
        lines.append(f'| {heading}度 | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {d["passed"]}/3 |')
    lines+=['','## 完整物理区域：补充方程回放','',
        '不压缩成矩形，直接在每个姿态评估29Oct已推导的摩擦/压力中心/力矩充分条件；另用显式四轮力分配核对可行性。系数未拟合。这是测量后的补充分析，不更改主验收规则，不是另一批独立测试。']
    m=result['secondary_full_robust_envelope']['metrics']
    lines += ['',f'完整保守物理区域回放：TP={m["TP"]}、TN={m["TN"]}、FP={m["FP"]}、FN={m["FN"]}，准确率{m["accuracy"]:.2%}。',
        '这说明矩形压缩额外拒绝了10个实际通过的姿态；但完整区域仍有同样3个漂移超限FP。接触合力/力矩可分配，不等于真实驱动与接触求解过程必然实现零滑动或有限位移；本次结果不能将静态wrench可行性当成位置保持保证。','',
        '## 同批历史实测数据回放','',
        '下表复用同一次已记录的运动结果，不是重新规划、重训或新增导航执行。阶跃速度试验没有保证满足理论加速度上限，因此属于运行筛查诊断，不用它们宣称动态安全边界获证。44条地图路线含定向边界诊断，亦不是自然地图成功率。','',
        '| 工况集 | 方法 | N | TP | TN | FP | FN |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for domain,groups in replay['domains'].items():
        for key in ['original_15_8_15','theory_0132_0123']:
            m=groups[key]['operational'];name='原15:8:15' if key=='original_15_8_15' else '理论0.132/0.123'
            lines.append(f'| {domain} | {name} | {m["N"]} | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} |')
    lines+=['','## 记录完整性与使用决定','',
        '首次ROS空响应处理错误未产生计分记录。之后发现将整车力施加于base_link自身质心会额外引入力矩，将该批12条记录整体隔离至attempt2_incorrect_application_point，不用于主指标；没有按是否通过筛选单条记录。参数、计划和阈值始终保持冻结。',
        f'有效主测量的最大合力核对误差{decision["max_force_error_n"]:.3g}N，最大整车质心附加力矩误差{decision["max_moment_error_nm"]:.3g}N m。',
        '结论是保持原生产参数，不据此重生成数据集或启动训练。理论矩形在本次验收中失利；完整物理区域保留可通行性的表现更好，但仍需处理实际接触/驱动引起的滑移，尚无端到端导航提升证据。',
        '本次仅使用一个本地CPU Gazebo，没有使用GPU或访问受保护最终测试。所有验证与定向复测任务已结束。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(decision,indent=2))


if __name__=='__main__':
    main()
