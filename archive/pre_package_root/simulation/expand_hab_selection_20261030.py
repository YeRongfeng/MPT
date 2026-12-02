"""32 development +32 sealed validation cases; no validation-guided fitting."""
import argparse
import json
import math
import shutil
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch

from simulation.hab_operational_calibration_20261029 import ROOT,RUN,plane_accept,write
from simulation.search_hab_physical_axes_20261029 import cyclic_sdf,confusion

OUT=ROOT/'simulation/diagnostics/hab_expanded_selection_20261030'
OLD=ROOT/'simulation/diagnostics/hab_theory_validation_20261030'
INCUMBENT=[15.,8.,13.2]
POOL=[[15.,a,b] for a in [8.,8.25,8.5,8.75,9.] for b in [13.05,13.2]]


def predictions(cases,parameters):
    refs={'hold':{'yaw':[0.]}}
    return [plane_accept(dict(c,mode='hold'),parameters,refs) for c in cases]


def prepare():
    OUT.mkdir(exist_ok=False)
    parent=json.loads((OLD/'wrench_validation/plan.json').read_text())
    scope=dict(parent['scope'])
    scope.update(force_reference='mass-proportional force at each link COM plus a free couple; total wrench checked',
        resources='one local CPU headless Gazebo;4 flat preflights+32 development+32 sealed validation; no GPU/training',
        selection_rule='empirical FP=0 first, maximize development TP; validation outcomes forbidden until candidate frozen',
        comparison='same legacy predicate, yaw36, ESDFmargin.15, original15:8:15 and incumbent15:8:13.2 fixed controls',
        limits='Local planar equivalent loads only. Directed new headings, not natural terrain/navigation or protected final evidence.')
    rng=np.random.default_rng(20261101)
    headings=np.array([15.,22.5,30.,37.5,52.5,60.,67.5,75.])
    dev_pool=[dict(angle_deg=float(a),heading_plane_deg=float(h+q*90))
              for a in np.arange(28.5,41.501,.5) for q in range(4) for h in headings]
    val_pool=[dict(angle_deg=float(a),heading_plane_deg=float(h+q*90+3.75))
              for a in np.arange(28.75,41.251,.5) for q in range(4) for h in headings]

    def select(pool,bands,per_quadrant):
        model_predictions=np.array([predictions(pool,p) for p in POOL])
        fractions=model_predictions.mean(0);uncertainty=fractions*(1-fractions)
        chosen=[]
        for low,high in bands:
            for quadrant in range(4):
                eligible=[i for i,c in enumerate(pool) if low<=c['angle_deg']<high and
                          quadrant*90<=c['heading_plane_deg']<(quadrant+1)*90]
                noise=rng.uniform(0,1e-6,len(eligible))
                order=sorted(zip(eligible,noise),key=lambda x:-(uncertainty[x[0]]+x[1]))
                assert len(order)>=per_quadrant
                for i,_ in order[:per_quadrant]:
                    chosen.append(dict(pool[i],selection_disagreement=float(uncertainty[i])))
        return chosen

    dev_poses=select(dev_pool,[(28.5,32.),(32.,35.),(35.,38.5),(38.5,42.)],1)
    val_poses=select(val_pool,[(28.5,35.),(35.,42.)],1)
    # Outcome-blind common-safe / common-reject controls, eight additional
    # unseen poses. The validation manifest is fixed before any dev measurement.
    for quadrant in range(4):
        val_poses.append(dict(angle_deg=23.25+quadrant*.5,heading_plane_deg=18.75+quadrant*90,selection_disagreement=0.))
        val_poses.append(dict(angle_deg=44.25+quadrant*.5,heading_plane_deg=26.25+quadrant*90,selection_disagreement=0.))
    assert len(dev_poses)==16 and len(val_poses)==16
    assert not({(c['angle_deg'],c['heading_plane_deg']) for c in dev_poses}&
               {(c['angle_deg'],c['heading_plane_deg']) for c in val_poses})

    def cases(poses,stage):
        result=[dict(c,stage=stage,yaw_moment_sign=sign) for c in poses for sign in [-1,1]]
        rng.shuffle(result)
        old=predictions(result,[15.,8.,15.]);current=predictions(result,INCUMBENT)
        for i,c in enumerate(result):c['predictions']=dict(original_15_8_15=bool(old[i]),incumbent_15_8_13p2=bool(current[i]))
        return result

    flats=[dict(c,predictions=dict(original_15_8_15=True,incumbent_15_8_13p2=True)) for c in parent['cases'][:4]]
    for label,rows in [('development',flats+cases(dev_poses,'development')),
                       ('validation',cases(val_poses,'sealed_validation'))]:
        dest=OUT/label;dest.mkdir()
        write(dest/'plan.json',dict(scope=dict(scope,evidence_label=label+'_directed_local_plane_not_final'),theory=parent['theory'],cases=rows))
        shutil.copy2(OLD/'wrench_validation/source_robot.urdf',dest/'source_robot.urdf')
    write(OUT/'PROTOCOL.json',dict(created_local=datetime.now().astimezone().isoformat(),
        approved_scope='User continued the proposed64 formal cases plus4 preflights,local CPU only',
        development=32,validation=32,flat_preflight=4,
        old_data_role='all previous80 load cases and8 repeats explicitly development only',
        candidate_pool_used_for_case_selection=POOL,
        optimizer='FP=0 then maximumTP; threshold sweep, original-code verification, closest-to-incumbent tie break',
        parameter_domain=dict(h=15.,min_edge_positive=True,min_le_max=True,max_edge_upper=13.241756382235128),
        no_validation_outcome_reads_before_selection=True,production_changes=False))
    print(json.dumps(dict(development_cases=36,validation_cases=32,dev_poses=dev_poses,val_poses=val_poses),indent=2))


def model_arrays(rows):
    angles=sorted({r['angle_deg'] for r in rows});lookup={a:i for i,a in enumerate(angles)}
    nx=torch.tensor(np.sin(np.radians(angles))[:,None],dtype=torch.float32)
    nz=torch.tensor(np.cos(np.radians(angles))[:,None],dtype=torch.float32)
    theta=torch.linspace(-torch.pi,torch.pi,37)[:-1]
    radius=15*torch.tan(torch.atan2(nx.abs(),nz.abs()))
    inv=torch.atan2(torch.sin(theta)[None,:]/nz,torch.cos(theta)[None,:])
    aa=(radius*torch.sin(inv).abs()).numpy();bb=(radius*torch.cos(inv).abs()).numpy()
    alpha=np.radians([r['angle_deg'] for r in rows]);heading=np.radians([r['heading_plane_deg'] for r in rows])
    yaw=np.arctan2(np.sin(heading),np.cos(alpha)*np.cos(heading))
    ix=((yaw+np.pi)%(2*np.pi))*36/(2*np.pi);lo=np.floor(ix).astype(int)%36;w=ix-np.floor(ix)
    ii=np.array([lookup[r['angle_deg']] for r in rows]);hi=(lo+1)%36
    delta=1.4*2*np.pi/36;critical=(1-.15/delta)/2
    need_lo=w<1-critical;need_hi=w>critical
    a_need=np.maximum(np.where(need_lo,aa[ii,lo],0.),np.where(need_hi,aa[ii,hi],0.))
    b_need=np.maximum(np.where(need_lo,bb[ii,lo],0.),np.where(need_hi,bb[ii,hi],0.))
    namespace=dict(torch=torch,np=np);exec((RUN/'frozen_legacy_predicate.py').read_text(),namespace)

    def original(a,b):
        namespace['SAFETY_COST_CONFIG']=SimpleNamespace(stability_h_meters=15.,stability_a_meters=float(a),stability_b_meters=float(b))
        safe=namespace['compute_map_yaw_bins'](nx,torch.zeros_like(nx),nz,yaw_bins=36).numpy()[:,0]>.5
        sdf=cyclic_sdf(safe)
        return (1-w)*sdf[ii,lo]+w*sdf[ii,hi]>=.15
    return a_need,b_need,original


def fit():
    assert not (OUT/'validation/trials.json').exists(), 'Validation already started: do not refit'
    assert not (OUT/'frozen_selection.json').exists()
    payload=json.loads((OUT/'development/trials.json').read_text());assert payload['complete']
    dev=[r for r in payload['trials'] if r['stage']=='development'];assert len(dev)==32
    rows=[];cohorts=[]
    for label,path in [('load64',OLD/'wrench_validation/trials.json'),
                       ('axis16',OLD/'axis_cap_validation/trials.json'),
                       ('repeat8',OLD/'wrench_validation/repeats36/trials.json')]:
        subset=[r for r in json.loads(path.read_text())['trials'] if r['stage']=='validation']
        rows+=subset;cohorts +=[label]*len(subset)
    rows+=dev;cohorts+=['new_development32']*32
    actual=np.array([r['passed'] for r in rows]);reward=actual&(np.array(cohorts)!='repeat8')
    a_need,b_need,original=model_arrays(rows)
    cap=json.loads((OUT/'PROTOCOL.json').read_text())['parameter_domain']['max_edge_upper']
    edges=sorted({0.,cap,*[float(v) for v in a_need if 1e-5<v<cap-1e-5]})
    regions=[];verified=0
    for low,high in zip(edges[:-1],edges[1:]):
        if high-low<1e-5:continue
        a=(low+high)/2
        active_neg=(a>a_need)&~actual
        upper=min(cap,float(b_need[active_neg].min())) if active_neg.any() else cap
        ahigh=min(high,upper)
        if ahigh-low<1e-5:continue
        a=(low+ahigh)/2
        positive=(a>a_need)&(b_need<upper)&reward
        bottom=float(b_need[positive].max()) if positive.any() else 0.
        b=(max(bottom,a)+upper)/2
        if not a<=b<upper:continue
        accepted=(a>a_need)&(b>b_need)
        check=original(a,b)
        assert np.array_equal(check,accepted), 'Threshold sweep differs from original ESDF classifier'
        assert not (accepted&~actual).any()
        verified+=1
        regions.append(dict(a_interval=[low,ahigh],b_interval=[bottom,upper],TP=int((accepted&reward).sum()),FP=0))
    best_tp=max(r['TP'] for r in regions);best=[r for r in regions if r['TP']==best_tp]
    feasible_points=[]
    # Prefer readable0.1-ratio parameters if they attain the same optimum.
    for a in np.round(np.arange(.1,cap,.1),5):
        for b in np.round(np.arange(a,cap,.1),5):
            accepted=(a>a_need)&(b>b_need)
            if not (accepted&~actual).any() and int((accepted&reward).sum())==best_tp:
                feasible_points.append((float(a),float(b)))
    if feasible_points:
        a,b=min(feasible_points,key=lambda x:(x[0]-8.)**2+(x[1]-13.2)**2)
    else:
        points=[]
        for r in best:
            low,high=r['a_interval'];bottom,upper=r['b_interval'];eps=min(1e-4,(high-low)/4)
            a=float(np.clip(8.,low+eps,high-eps));epsb=min(1e-4,(upper-max(bottom,a))/4)
            b=float(np.clip(13.2,max(bottom+epsb,a),upper-epsb));points.append((a,b))
        a,b=min(points,key=lambda x:(x[0]-8.)**2+(x[1]-13.2)**2)
    accepted=original(a,b)
    assert np.array_equal(accepted,(a>a_need)&(b>b_need))
    assert not(accepted&~actual).any() and int((accepted&reward).sum())==best_tp
    metrics={}
    for label in sorted(set(cohorts)):
        mask=np.array(cohorts)==label
        metrics[label]=dict(N=int(mask.sum()),selected=confusion(accepted[mask],actual[mask]),
            incumbent=confusion(original(8.,13.2)[mask],actual[mask]))
    cases=json.loads((OUT/'validation/plan.json').read_text())['cases']
    selected=[15.,a,b]
    val_predictions=predictions(cases,selected)
    frozen=dict(frozen_local=datetime.now().astimezone().isoformat(),candidate=selected,incumbent=INCUMBENT,
        objective='FP=0 over old88+new32 development, then maximize main developmentTP; prefer closest incumbent',
        development_only=True,validation_outcomes_read=False,sweep_regions=verified,optimal_TP=best_tp,
        optimal_regions=best,development_metrics=metrics,
        validation_predictions=[dict(trial_id=i,accepted=bool(v)) for i,v in enumerate(val_predictions)])
    write(OUT/'frozen_selection.json',frozen)
    print(json.dumps(frozen,indent=2))


def summarize():
    selected=json.loads((OUT/'frozen_selection.json').read_text())
    payload=json.loads((OUT/'validation/trials.json').read_text());assert payload['complete']
    rows=payload['trials'];plan=json.loads((OUT/'validation/plan.json').read_text())
    assert len(rows)==32 and all(r['trial_id']==i and r['angle_deg']==plan['cases'][i]['angle_deg'] and
        r['heading_plane_deg']==plan['cases'][i]['heading_plane_deg'] and
        r['predictions']==plan['cases'][i]['predictions'] and r['valid_reset'] for i,r in enumerate(rows))
    actual=np.array([r['passed'] for r in rows])
    methods={label:np.array([r['predictions'][label] for r in rows]) for label in ['original_15_8_15','incumbent_15_8_13p2']}
    methods['selected_candidate']=np.array([r['accepted'] for r in selected['validation_predictions']])
    metrics={}
    for label,a in methods.items():
        m=confusion(a,actual);m.update(N=32,accuracy=(m['TP']+m['TN'])/32,
            precision=m['TP']/(m['TP']+m['FP']) if m['TP']+m['FP'] else None)
        metrics[label]=m
    current=metrics['incumbent_15_8_13p2'];new=metrics['selected_candidate']
    failed_selected=[dict(trial_id=r['trial_id'],angle_deg=r['angle_deg'],heading_plane_deg=r['heading_plane_deg'],
        yaw_moment_sign=r['yaw_moment_sign'],drift_m=r['max_loaded_drift_m'],terminal_speed_mps=r['terminal_speed_mps'],
        tilt_deg=r['max_plane_relative_tilt_deg'],failure_reasons=r['failure_reasons'])
        for r,a in zip(rows,methods['selected_candidate']) if a and not r['passed']]
    result=dict(complete=True,evidence_label='sealed32_directed_validation_after_development32_not_navigation',
        candidate=selected['candidate'],incumbent=INCUMBENT,validation_metrics=metrics,
        improves_FP_then_TP=(new['FP']<current['FP'] or new['FP']==current['FP'] and new['TP']>current['TP']),
        no_validation_guided_refit=True,production_changed=False,
        observed_pass=int(actual.sum()),observed_fail=int((~actual).sum()),
        selected_false_positives=failed_selected,
        loaded_validation_cases=sum(r['load_applied'] for r in rows),
        max_force_residual_n=max(r['wrench_sum_force_residual_n'] for r in rows),
        max_moment_residual_nm=max(r['wrench_sum_moment_residual_nm'] for r in rows))
    write(OUT/'result.json',result)
    lines=['# 新增32组选参与32组独立验证','',
        f'冻结候选：{selected["candidate"]}；固定对照：{INCUMBENT}。',
        '4次平地预检、32个开发工况、32个独立验证工况均完成。16个新斜向姿态各测试正反yaw力矩；验证另含共同允许/共同拒绝对照。车辆、摩擦、载荷范围及通过阈值保持不变。',
        '开发工况优先覆盖旧最优区域内的参数预测分歧；验证计划在任何新测量前冻结，验证结果在选参冻结前未被读取。旧80+8数据本轮明确作为开发数据，不再冒充新验证。','',
        '## 独立验证32组','',
        '正类=实际通过载荷保持标准；预测正类=参数判据放行。该结果不是闭环规划成功率。','',
        '| 参数方案 | N | TP | TN | FP | FN | 准确率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    names={'original_15_8_15':'原15:8:15','incumbent_15_8_13p2':'对照15:8:13.2',
           'selected_candidate':'新候选'+':'.join(f'{v:g}' for v in selected['candidate'])}
    for key in methods:
        m=metrics[key];lines.append(f'| {names[key]} | 32 | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} | {m["accuracy"]:.2%} |')
    lines += ['',f'按先降低FP、再增加TP的优先级，候选是否严格改善：{result["improves_FP_then_TP"]}。',
        '本轮不根据验证结果重新改参数，亦未改生产参数、数据集或权重。局部平面等效载荷仍不能替代实际启停、转向和粗糙地图验证。','',
        '## 新候选误放行的具体工况','',
        '| 坡度/度 | 朝向/度 | yaw力矩符号 | 加载漂移/cm | 末速度m/s | 相对坡面倾角/度 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in failed_selected:
        lines.append(f'| {r["angle_deg"]:.3f} | {r["heading_plane_deg"]:.3f} | {r["yaw_moment_sign"]} | {100*r["drift_m"]:.3f} | {r["terminal_speed_mps"]:.6f} | {r["tilt_deg"]:.6f} |')
    lines += ['',
        '本轮2次FP是同一个几何姿态在正反力矩下的加载漂移超标，不能称为2个不同地形或2次翻覆。保持10cm阈值不变，未把这些结果事后改判通过。','',
        '## 开发数据成绩（不与验证混算）','',
        '| 数据 | 参数 | N | TP | TN | FP | FN |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for label,m in selected['development_metrics'].items():
        for key in ['incumbent','selected']:
            v=m[key];lines.append(f'| {label} | {key} | {m["N"]} | {v["TP"]} | {v["TN"]} | {v["FP"]} | {v["FN"]} |')
    lines+=['',
        '旧load64、axis16、repeat8及新增development32均为开发数据，不能称为本轮独立验证；开发集合的定向采样比例也不是自然地图分布。',
        '候选把部分可行域从纵向陡坡转移到斜向姿态，不能只汇总TP净增加而隐藏旧工况上的损失。']
    for label in ['load64','axis16','new_development32']:
        m=selected['development_metrics'][label]
        lines.append(f'- {label}：TP从{m["incumbent"]["TP"]}变为{m["selected"]["TP"]}，FP从{m["incumbent"]["FP"]}变为{m["selected"]["FP"]}。')
    lines += ['',
        f'验证合力/合力矩核对最大误差为{result["max_force_residual_n"]:.3g}N/{result["max_moment_residual_nm"]:.3g}N m。',
        '本轮仍仅测试局部平面等效载荷保持，固定全局坡向和同一运动设计范围。正反力矩下的32次验证覆盖16个新几何姿态，不应称为32个不同几何姿态。',
        '测量阶段没有改车辆、摩擦、载荷范围或通过阈值。FP=0是有限样本上的经验结果，不是未来误放行概率为零的保证。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','fit','summarize']);a=p.parse_args()
    {'prepare':prepare,'fit':fit,'summarize':summarize}[a.action]()
