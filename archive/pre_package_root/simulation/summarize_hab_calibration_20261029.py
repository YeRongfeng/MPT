"""Report the frozen multi-domain decision without changing any thresholds."""
import json
from datetime import datetime

from simulation.hab_operational_calibration_20261029 import RUN,write


def main():
    fit=json.loads((RUN/'frozen_candidate.json').read_text())
    real=json.loads((RUN/'validation_result.json').read_text())
    secondary=json.loads((RUN/'second_plane_validation/result.json').read_text())
    rule=json.loads((RUN/'MULTIDOMAIN_ADMISSION_RULE.json').read_text())
    metrics={
        'development200':{'original':fit['baseline_development'],'candidate':fit['candidate']['development']},
        'real_map44':real['metrics'],
        'unseen_plane48':secondary['metrics']}
    development=json.loads((RUN/'plane_trials.json').read_text())
    development_rows=[r for r in development['trials'] if r['stage']=='development']
    totals={'development200':(len(development_rows),sum(r['passed'] for r in development_rows)),
            'real_map44':(real['route_count'],sum(r['passed'] for r in real['observations'])),
            'unseen_plane48':(secondary['metrics']['original']['trials'],secondary['metrics']['original']['observed_pass'])}
    for key,groups in metrics.items():
        n,positive=totals[key]
        for m in groups.values():
            tp,fp=m['accepted_observed_pass'],m['accepted_observed_fail']
            m.update(N=n,TP=tp,TN=n-positive-fp,FP=fp,FN=positive-tp)
    secondary_rows=[r for r in json.loads((RUN/'second_plane_validation/plane_trials.json').read_text())['trials'] if r['stage']=='validation']
    attitude_failure_counts={
        'development200':sum('attitude_instability' in r['failure_reasons'] for r in development_rows),
        'unseen_plane48':sum('attitude_instability' in r['failure_reasons'] for r in secondary_rows),
        'real_map44':sum('excessive_body_tilt' in r['failure_reasons'] for r in real['observations'])}
    domain={}
    for label in ['real_map44','unseen_plane48']:
        old,new=metrics[label]['original'],metrics[label]['candidate']
        no_regression=(new['accepted_observed_pass']>=old['accepted_observed_pass']
                       and new['accepted_observed_fail']<=old['accepted_observed_fail'])
        strict=no_regression and (new['accepted_observed_pass']>old['accepted_observed_pass']
                                  or new['accepted_observed_fail']<old['accepted_observed_fail'])
        domain[label]=dict(nonregression=no_regression,strict_improvement=strict)
    admitted=all(value['nonregression'] for value in domain.values()) and any(value['strict_improvement'] for value in domain.values())
    result=dict(complete=True,completed_local=datetime.now().isoformat(),
        evidence_label='pilot_effective_ratio_calibration_not_final',
        original_parameters=fit['original'],candidate_parameters=fit['candidate']['parameters'],
        parameter_semantics='effective legacy h/min_edge/max_edge ratios, not actual body geometry',
        validation_admitted=admitted,validation_admission_scope='comprehensive operational screening only; not physical h/a/b identification',
        attitude_threshold_failure_counts=attitude_failure_counts,
        domain_decisions=domain,metrics=metrics,rule=rule,
        production_configuration_changed=False,new_training_started=False,
        calibrated_sample_sizes=dict(flat_reference=27,development=200,real_map=44,unseen_plane=48),
        limitations=['Real-map set includes4 deliberately selected boundary routes; not a natural-map success-rate estimate',
            'Operational failures include tracking, slip and goal completion; not all are overturning',
            'Positive pilot comparison does not certify general safety or improved trained-network performance'])
    write(RUN/'FINAL_RESULT.json',result)
    lines=['# h/a/b 综合运行筛查：双域比较及完整混淆矩阵','',
        f'原参数：{fit["original"]}。冻结候选：{fit["candidate"]["parameters"]}。',
        f'独立双域综合运行筛查规则通过：**{admitted}**。这不代表物理稳定性参数标定成功。',
        f'各域触发姿态阈值的失败数：{attitude_failure_counts}。缺少姿态失稳负样本，不能据此验证倾覆检出能力。',
        '参数为旧接口中的有效比例；车辆真实几何、物理模型及生产配置保持不变。','',
        '正类为按原综合运行标准实际通过，预测正类为判据放行；这些不是物理倾覆标签。', '',
        '| 工况集 | 参数 h:a:b | N | TP | TN | FP | FN |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    names={'development200':'开发200次','real_map44':'真实地图44条','unseen_plane48':'新坡面48次'}
    for key,groups in metrics.items():
        for label,parameters in [('original',fit['original']),('candidate',fit['candidate']['parameters'])]:
            m=groups[label];parameter_text=':'.join(f'{v:g}' for v in parameters)
            lines.append(f'| {names[key]} | {parameter_text} | {m["N"]} | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} |')
    lines += ['',
        '验收要求两个独立域均不减少实际通过工况的保留数、不增加实际未通过工况的放行数，至少一个域严格改善。规则在任何真实地图分歧工况和二级测量前冻结。',
        '真实地图基础40条预测一致，额外4条按冻结预测分歧选取，未按实际结果筛选。二级验证使用未参与拟合的30/36/42°坡面、15/60/195/240°朝向、0.6m/s及±0.05rad/s转向，参数未重拟合。',
        '开发与新坡面的操作标准包括平地实测响应参照、滑移/轨迹/航向误差和制动；真实地图包括导航完成、低速、倾角和走廊要求。不能将所有未通过归为倾覆，也不能将有效参数当真实车体尺寸。',
        '有效3参数的共同缩放不可辨识，因此h固定15，只拟合min_edge和max_edge；冻结原稳定性公式、36-bin yaw-ESDF和0.15m裕量。',
        '平地参考最大重复位置差约1.97cm。此前不合格复位、模型销毁崩溃、时钟停滞的记录均归档，未混入标定样本。',
        '本次未改生产参数、未重生成数据或启动训练。即使本轮通过，也只支持已测工况的筛查改善，不承诺网络重训后必然提升，不构成普遍安全认证。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
