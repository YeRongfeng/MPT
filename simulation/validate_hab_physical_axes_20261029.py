"""Freeze and assess new trials for a body-axis effective support candidate."""
import argparse
import json
import shutil
from collections import Counter
from dataclasses import replace

import numpy as np

from geometry.scout import SCOUT_GEOMETRY, support_margin
from simulation.hab_operational_calibration_20261029 import ROOT, RUN, plane_accept, write
from simulation.search_hab_physical_axes_20261029 import OUT, queries, cyclic_sdf, confusion

FRESH = OUT/'fresh_validation'


def prepare():
    FRESH.mkdir(exist_ok=False)
    joint = json.loads((OUT/'joint_development_result.json').read_text())
    winner = joint['dominates_previous_candidate']['winner']
    candidate = dict(h_m=joint['h_m'], a_m=round(winner['a_m'], 3), b_m=round(winner['b_m'], 3))
    scope = json.loads((RUN/'scope.json').read_text())
    scope.update(evidence_label='prospective_effective_body_axis_ratio_validation_not_final',
        commands={k:scope['commands'][k] for k in ['hold','straight08','left08','right08']},
        plane_angles_deg=[24.,32.,38.,44.], plane_headings_deg=[22.5,67.5,202.5,247.5],
        fit_rule='No fit on this dataset. Previous200+48 known trials are now development, not independent validation.',
        reset_mode='unchanged fresh instances, isolated command namespaces, restart every6 trials',
        validation_rule='same comprehensive operating labels; candidate TP>=original TP and FP<=original FP, with at least one strict; also compare previous legacy candidate',
        physical_claim='effective x/y support screening only; actual physical h/a/b and collision geometry unchanged',
        resources='one local CPU headless Gazebo,12 flat references+64 new tests; no GPU/training')
    cases = [dict(stage='flat_reference', angle_deg=0., heading_plane_deg=0., mode=mode, repeat=i)
             for mode in scope['commands'] for i in range(3)]
    tests = [dict(stage='validation', angle_deg=a, heading_plane_deg=h, mode=mode, repeat=0)
             for a in scope['plane_angles_deg'] for h in scope['plane_headings_deg'] for mode in scope['commands']]
    np.random.default_rng(20261030).shuffle(tests)
    write(FRESH/'plane_plan.json', dict(scope=scope, cases=cases+tests))
    write(FRESH/'frozen_candidate.json', dict(**candidate, selected_from_known248_development_only=True,
        same_original_comprehensive_labels=True, physical_geometry_changed=False))
    shutil.copy2(RUN/'source_robot.urdf', FRESH/'source_robot.urdf')
    source=(ROOT/'simulation/ros_ws/src/mpt_simulation_bridge/scripts/calibrate_hab_operational_20261029.py').read_text()
    source=source.replace('sys.path.insert(0,str(Path(__file__).resolve().parents[5]))', 'sys.path.insert(0,'+repr(str(ROOT))+')')
    source=source.replace('from simulation.hab_operational_calibration_20261029 import RUN, write',
        'from simulation.hab_operational_calibration_20261029 import RUN as BASE_RUN, write\nRUN=BASE_RUN/"physical_axes_search/fresh_validation"')
    source=source.replace("if case['stage']=='development':", "if case['stage']=='validation':")
    (FRESH/'measure.py').write_text(source)
    print(json.dumps(dict(candidate=candidate,total=76,flat=12,new_tests=64),indent=2))


def freeze():
    assert not (FRESH/'frozen_predictions.json').exists()
    payload=json.loads((FRESH/'plane_trials.json').read_text())
    assert len(payload['trials'])==12 and all(r['stage']=='flat_reference' for r in payload['trials'])
    plan=json.loads((FRESH/'plane_plan.json').read_text())
    indexed=[(i,r) for i,r in enumerate(plan['cases']) if r['stage']=='validation']
    rows=[r for _,r in indexed];refs=payload['flat_references'];predictions={}
    for label,parameters in [('original_legacy',[15.,8.,15.]),('previous_legacy',[15.,8.5,10.])]:
        predictions[label]=[dict(trial_id=i,accepted=plane_accept(r,parameters,refs)) for i,r in indexed]
    p=json.loads((FRESH/'frozen_candidate.json').read_text())
    g=replace(SCOUT_GEOMETRY,wheelbase_m=2*p['a_m'],track_m=2*p['b_m'])
    angles=sorted({r['angle_deg'] for r in rows});alpha=np.radians(angles)[:,None]
    normals=np.stack([np.sin(alpha),np.zeros_like(alpha),np.cos(alpha)],-1)
    yaw=-np.pi+np.arange(36)*2*np.pi/36
    sdf=cyclic_sdf(support_margin(normals,yaw,g)>0)
    ii,lo,w=queries(rows,refs,{a:i for i,a in enumerate(angles)})
    accepted=((1-w)*sdf[ii,lo]+w*sdf[ii,(lo+1)%36]).min(axis=1)>=.15
    predictions['physical_axes_candidate']=[dict(trial_id=i,accepted=bool(a)) for (i,_),a in zip(indexed,accepted)]
    write(FRESH/'frozen_predictions.json',dict(frozen_before_new64_trials=True,predictions=predictions))
    print(json.dumps({k:sum(r['accepted'] for r in v) for k,v in predictions.items()},indent=2))


def summarize():
    payload=json.loads((FRESH/'plane_trials.json').read_text())
    assert payload['complete'] and len(payload['trials'])==76
    rows=[r for r in payload['trials'] if r['stage']=='validation']
    assert len(rows)==64 and all(r['valid_reset'] for r in rows)
    predictions=json.loads((FRESH/'frozen_predictions.json').read_text())['predictions']
    observed=np.array([r['passed'] for r in rows]);metrics={}
    for label,p in predictions.items():
        lookup={r['trial_id']:r['accepted'] for r in p}
        accepted=np.array([lookup[r['trial_id']] for r in rows])
        false_positives=[r for r,a in zip(rows,accepted) if a and not r['passed']]
        metrics[label]=dict(N=len(rows),**confusion(accepted,observed),
            fp_failure_reasons=dict(Counter(reason for r in false_positives for reason in r['failure_reasons'])))
    candidate=metrics['physical_axes_candidate'];decisions={}
    for label in ['original_legacy','previous_legacy']:
        baseline=metrics[label]
        no_regression=candidate['TP']>=baseline['TP'] and candidate['FP']<=baseline['FP']
        decisions[label]=dict(nonregression=no_regression,strict_improvement=no_regression and
            (candidate['TP']>baseline['TP'] or candidate['FP']<baseline['FP']))
    result=dict(evidence_label='prospective_new64_operational_validation_not_final',complete=True,
        candidate=json.loads((FRESH/'frozen_candidate.json').read_text()),metrics=metrics,decisions=decisions,
        admissible_vs_original=decisions['original_legacy']['strict_improvement'],
        observed_pass=int(observed.sum()),observed_fail=int((~observed).sum()),
        failure_reasons=dict(Counter(s for r in rows for s in r['failure_reasons'])),
        no_validation_refit=True,physical_geometry_changed=False,production_configuration_changed=False)
    write(FRESH/'result.json',result)
    lines=['# 修正车体坐标轴后的有效 h/a/b：新工况验证','',
        '冻结参数：h=0.2262438108m、有效前后半距a=0.131m、有效左右半距b=0.152m。真实车体支撑半距仍为0.249m、0.29153m。',
        '候选配合 geometry/scout.py 的真实XY-yaw/支撑投影判据；不能仅将三值填入旧min_edge/max_edge接口。',
        '旧200+48次数据明确归入新搜索的开发集；本次12次新平地参考加64个新坡面工况为前瞻验证，候选未重拟合。',
        '正类仍为原综合运行标准下实际通过；预测正类为判据放行。车辆物理参数、控制指令、通过阈值与36-bin/0.15m距离场裕量保持一致。','',
        '| 判据 | N | TP | TN | FP | FN |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for label,m in metrics.items():
        lines.append(f'| {label} | {m["N"]} | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} |')
    lines+=['',f'对原参数是否满足预先冻结的严格改善规则：{result["admissible_vs_original"]}。',
        '规则要求TP不减少、FP不增加且至少一项严格改善，失败后不改阈值或重新选参。',
        '这是运行筛查对照，并非倾覆安全认证，也未证明重训后导航成功率提高。未修改生产参数、数据或模型权重。']
    (FRESH/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','freeze','summarize']);args=parser.parse_args()
    {'prepare':prepare,'freeze':freeze,'summarize':summarize}[args.action]()
