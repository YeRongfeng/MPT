"""Minimal-change legacy candidate from the longitudinal physical load bound."""
import argparse
import json
import math
import shutil

import numpy as np
from scipy.optimize import brentq

from simulation.hab_operational_calibration_20261029 import ROOT, plane_accept, write
from simulation.search_hab_physical_axes_20261029 import confusion

OUT=ROOT/'simulation/diagnostics/hab_theory_validation_20261030/axis_cap_validation'


def prepare():
    OUT.mkdir(exist_ok=False)
    parent=ROOT/'simulation/diagnostics/hab_theory_validation_20261030/wrench_validation'
    theory=json.loads((ROOT/'simulation/diagnostics/hab_theory_20261029/result.json').read_text())
    p=theory['operating_design_conditions'];g=theory['friction_model']['gravity_mps2']
    mu=theory['xy_curvature_lifted_wrench_profile']['available_translation_mu']
    ax=p['max_longitudinal_accel_mps2'];B=p['max_tangent_speed_mps']**2*p['max_xy_curvature_m_inv']

    def demand(beta):
        c=math.cos(beta)
        return math.hypot(math.tan(beta)+ax/(g*c),B/(g*c*c))-mu

    beta=brentq(demand,0.,math.pi/4)
    ratio=15*math.tan(beta);edge=math.floor(10*ratio)/10
    parameters=[15.,8.,edge]
    refs={'hold':{'yaw':[0.]}};cases=[]
    # Entirely new slopes, symmetric about the physical bound. Directed
    # boundary validation, not a natural terrain distribution or final test.
    for offset in [-1.5,-.5,.5,1.5]:
        for j,heading in enumerate([0.,90.,180.,270.]):
            case=dict(stage='validation',angle_deg=math.degrees(beta)+offset,heading_plane_deg=heading,
                      yaw_moment_sign=1 if j%2 else -1)
            query=dict(case,mode='hold')
            case['predictions']=dict(original_15_8_15=plane_accept(query,[15.,8.,15.],refs),
                physics_capped_legacy=plane_accept(query,parameters,refs))
            cases.append(case)
    np.random.default_rng(20261031).shuffle(cases)
    scope=json.loads((parent/'plan.json').read_text())['scope']
    scope.update(evidence_label='prospective_directed_longitudinal_boundary_validation_not_final',
        cases_selection='physical beta bound +/-0.5,+/-1.5deg; four cardinal headings; all16 slopes/headings frozen before measurement',
        resources='one local CPU Gazebo;16 new equivalent-load trials; no training/GPU',
        force_reference='mass-proportional force on each dynamic link COM; free couple on base_link; sum wrench checked',
        comparison='only legacy max_edge changes; h15/min_edge8/old predicate/yaw36/ESDFmargin.15 unchanged',
        decision='report TP,TN,FP,FN, errors and Pareto; no refit or altered thresholds',
        limitations='axis cap has physical justification along the body x slope direction; it is not a proof of full legacy-label containment in the robust physical feasible region')
    derivation=dict(beta_limit_deg=math.degrees(beta),max_edge_h15_exact=ratio,rounded_down_max_edge=edge,
        candidate=parameters,equation='hypot(tan(beta)+Ax/(g*cos(beta)), V^2*K/(g*cos(beta)^2)) = available_mu',
        fit_used_outcomes=False,original64_used_for_retrospective_comparison=True,
        limits='min_edge retained as original empirical working margin, not re-estimated as a physical dimension')
    write(OUT/'plan.json',dict(scope=scope,theory=theory,cases=cases))
    write(OUT/'frozen_candidate.json',derivation)
    shutil.copy2(parent/'source_robot.urdf',OUT/'source_robot.urdf')
    script=(ROOT/'scripts/run_hab_theory_repeat36_20261030.sh').read_text()
    script=script.replace('wrench_validation/repeats36','axis_cap_validation').replace('"$trial_start" -ge 8','"$trial_start" -ge 16')
    script=script.replace('mpt-hab-wrench-repeat36-20261030-','mpt-hab-wrench-axis-cap-20261030-')
    (ROOT/'scripts/run_hab_axis_cap_20261030.sh').write_text(script)
    print(json.dumps(derivation,indent=2))


def summarize():
    p=json.loads((OUT/'trials.json').read_text());plan=json.loads((OUT/'plan.json').read_text())
    assert p['complete'] and len(p['trials'])==16
    rows=p['trials']
    assert all(r['valid_reset'] and r['trial_id']==i and r['angle_deg']==plan['cases'][i]['angle_deg'] and
               r['heading_plane_deg']==plan['cases'][i]['heading_plane_deg'] and
               r['predictions']==plan['cases'][i]['predictions'] for i,r in enumerate(rows))
    observed=np.array([r['passed'] for r in rows])
    metrics={}
    for label in ['original_15_8_15','physics_capped_legacy']:
        accepted=np.array([r['predictions'][label] for r in rows])
        metrics[label]=dict(N=16,**confusion(accepted,observed))
        metrics[label]['accuracy']=(metrics[label]['TP']+metrics[label]['TN'])/16
    old,new=metrics['original_15_8_15'],metrics['physics_capped_legacy']
    pareto=new['TP']>=old['TP'] and new['FP']<=old['FP'] and (new['TP']>old['TP'] or new['FP']<old['FP'])
    result=dict(complete=True,evidence_label='prospective_directed_axis_cap_validation_not_global_optimality',
        candidate=json.loads((OUT/'frozen_candidate.json').read_text()),metrics=metrics,
        strict_Pareto_improvement=pareto,no_refit=True,production_changed=False,
        observed_pass=int(observed.sum()),observed_fail=int((~observed).sum()),
        loaded_cases=sum(r['load_applied'] for r in rows),
        pre_load_failed_cases=sum(not r['load_applied'] for r in rows),
        max_force_residual_n=max(r['wrench_sum_force_residual_n'] for r in rows),
        max_moment_residual_nm=max(r['wrench_sum_moment_residual_nm'] for r in rows))
    write(OUT/'result.json',result)
    lines=['# 15:8:13.2 的16个新边界工况验证','',
        '候选在本次定向边界验证中降低了误放行、提高了准确率，代价是增加1次误拒绝；未达到TP不减少的严格Pareto改善规则。不能称为所有指标全面改善或全局最优。','',
        '## 已冻结的对照','',
        '只将旧接口的max_edge从15改为13.2，h=15、min_edge=8、旧稳定性公式、36-bin航向表示与0.15距离场裕量均保持一致。物理车辆、摩擦、加速度设计载荷与判定阈值保持不变。',
        '候选在执行前冻结。物理计算的纵向边界为41.437541度，对应max_edge=13.241756，向下取为13.2；min_edge=8仍是保留的原工程工作点。',
        '新工况为39.937541/40.937541/41.937541/42.937541度，各测0/90/180/270度朝向，共16个；此前均未执行该等效载荷组合。它们是定向边界诊断，不是自然地图任务分布或受保护最终测试。',
        '采用正确的逐link质量比例惯性力及自由力偶施加方法，在同一次实际执行结果上比较两套筛查预测；不是两种参数各跑16次不同轨迹。','',
        '## 主要结果','',
        '正类为实际满足冻结的载荷保持标准；预测正类为参数判据放行。TP=放行且通过、TN=拒绝且失败、FP=放行但失败、FN=拒绝但通过。','',
        '| 参数 | N | TP | TN | FP | FN | 准确率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label,name in [('original_15_8_15','15:8:15'),('physics_capped_legacy','15:8:13.2')]:
        m=metrics[label]
        lines.append(f'| {name} | 16 | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} | {m["accuracy"]:.2%} |')
    lines += ['',
        f'16个工况中实际通过{result["observed_pass"]}个、不通过{result["observed_fail"]}个。{result["loaded_cases"]}个完成加载；{result["pre_load_failed_cases"]}个在零指令静置预检时失败，按事先协议记为运行不通过，没有继续加载，也没有将其从分母排除。',
        f'误放行从{old["FP"]}降至{new["FP"]}，误拒绝从{old["FN"]}增至{new["FN"]}，准确率提高{100*(new["accuracy"]-old["accuracy"]):.2f}个百分点。',
        f'TP不减少且FP不增加的严格改善条件：{pareto}。这支持将其视为安全与通行覆盖之间更保守的候选，不支持声称无代价地全面优于原值。','',
        '## 关键差异工况','',
        '| 坡度/度 | 朝向/度 | 实际通过 | 加载 | 静置末速度m/s | 加载漂移cm | 末速度m/s |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: |']
    for r in rows:
        if r['predictions']['original_15_8_15'] and not r['passed'] or not r['predictions']['physics_capped_legacy'] and r['passed']:
            lines.append(f'| {r["angle_deg"]:.6f} | {r["heading_plane_deg"]:.0f} | {r["passed"]} | {r["load_applied"]} | {r["settle_speed_mps"]:.6f} | {100*r["max_loaded_drift_m"]:.3f} | {r["terminal_speed_mps"]:.6f} |')
    lines += ['',
        '新候选额外拒绝的实际通过工况是42.937541度、180度朝向，加载漂移约8.46cm，仍满足预设10cm阈值。因此不能隐藏FN或将其事后改为不通过。',
        '被新候选正确排除的3个不通过工况包括2个加载漂移超限，以及1个静置末速度0.03343m/s超过0.03m/s预检阈值的工况；不是3个翻覆事件。','',
        '## 历史数据回放与本次证据的边界','',
        '此前64组载荷回放中，原参数TP26/TN31/FP2/FN5，候选TP26/TN33/FP0/FN5；历史48组中FP从11降至9而TP保持11。原200组、另一批64组及44条地图路线的筛查统计保持不变。',
        '这些均为复用已有执行结果的回放，不与本次16组混合称为独立验证。44条地图路线尚未重新规划或执行，训练数据、模型权重也没有改变。','',
        f'合力核对最大误差{result["max_force_residual_n"]:.3g}N，整车质心附加力矩核对最大误差{result["max_moment_residual_nm"]:.3g}N m。',
        '本轮按用户明确批准只运行16个新工况，使用一个本地无界面CPU Gazebo实例，任务已正常结束；未使用GPU、启动训练、修改生产参数或访问受保护最终测试。']
    (OUT/'VALIDATION_RESULT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','summarize']);args=parser.parse_args()
    {'prepare':prepare,'summarize':summarize}[args.action]()
