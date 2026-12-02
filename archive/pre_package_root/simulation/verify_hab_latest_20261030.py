"""Frozen latest-candidate cross-checks and a reviewable confirmatory protocol."""
import argparse
import json
import math
import shutil
from collections import Counter
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import map_coordinates

from simulation.hab_operational_calibration_20261029 import ROOT,RUN,plane_accept,write
from simulation.search_hab_physical_axes_20261029 import confusion

OUT=ROOT/'simulation/diagnostics/hab_latest_confirmation_20261030'
HISTORY=ROOT/'simulation/diagnostics/hab_theory_validation_20261030'
EXPANDED=ROOT/'simulation/diagnostics/hab_expanded_selection_20261030'
METHODS={'original':[15.,8.,15.],'conservative':[15.,8.,13.2],'latest':[15.,8.8,9.3]}


def predict(cases,params):
    refs={'hold':{'yaw':[0.]}}
    return [plane_accept(dict(r,mode='hold'),params,refs) for r in cases]


def metrics(pred,observed):
    p=np.array(pred,dtype=bool);y=np.array(observed,dtype=bool);m=confusion(p,y)
    m.update(N=len(y),precision=m['TP']/(m['TP']+m['FP']) if m['TP']+m['FP'] else None,
             recall=m['TP']/(m['TP']+m['FN']) if m['TP']+m['FN'] else None)
    return m


def replay():
    OUT.mkdir(exist_ok=True)
    sources=[('load64',HISTORY/'wrench_validation/trials.json','validation'),
        ('axis16',HISTORY/'axis_cap_validation/trials.json','validation'),
        ('repeat8',HISTORY/'wrench_validation/repeats36/trials.json','validation'),
        ('expanded_development32',EXPANDED/'development/trials.json','development'),
        ('expanded_validation32',EXPANDED/'validation/trials.json','sealed_validation')]
    domains={}
    for label,path,stage in sources:
        payload=json.loads(path.read_text());rows=[r for r in payload['trials'] if r['stage']==stage]
        domains[label]={name:metrics(predict(rows,params),[r['passed'] for r in rows]) for name,params in METHODS.items()}
    for label,path,stage in [('step200',RUN/'plane_trials.json','development'),
        ('step48',RUN/'second_plane_validation/plane_trials.json','validation'),
        ('step64',RUN/'physical_axes_search/fresh_validation/plane_trials.json','validation')]:
        payload=json.loads(path.read_text());rows=[r for r in payload['trials'] if r['stage']==stage]
        domains[label]={name:metrics([plane_accept(r,params,payload['flat_references']) for r in rows],
            [r['passed'] for r in rows]) for name,params in METHODS.items()}

    grid=np.load(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz')
    real=json.loads((RUN/'validation_result.json').read_text());rows=real['observations'];map_predictions={}
    for name,params in METHODS.items():
        namespace=dict(torch=torch,np=np,math=math,SAFETY_COST_CONFIG=SimpleNamespace(
            stability_h_meters=params[0],stability_a_meters=params[1],stability_b_meters=params[2]))
        exec((RUN/'frozen_legacy_predicate.py').read_text(),namespace)
        exec((RUN/'frozen_esdf.py').read_text(),namespace)
        safe=namespace['compute_map_yaw_bins'](*(torch.tensor(grid[k],dtype=torch.float32)
            for k in ['normal_x','normal_y','normal_z']),yaw_bins=36)
        esdf=namespace['generate_sdf_from_yaw_stability'](safe,voxel_size_xy=float(grid['x'][1]-grid['x'][0]),yaw_weight=1.4).numpy()
        wrapped=np.concatenate([esdf[:,:,-1:],esdf,esdf[:,:,:1]],axis=2);pred=[]
        for row in rows:
            path=np.array(json.loads((RUN/'validation/plans/calibration_reference'/f'task_{row["task_id"]:03d}.json').read_text())['path'])
            coords=np.array([(path[:,1]-grid['y'][0])/(grid['y'][1]-grid['y'][0]),
                (path[:,0]-grid['x'][0])/(grid['x'][1]-grid['x'][0]),((path[:,2]+np.pi)%(2*np.pi))*36/(2*np.pi)+1])
            margin=float(map_coordinates(wrapped,coords,order=1,mode='nearest').min())
            pred.append(dict(task_id=row['task_id'],accepted=margin>=.15,minimum_esdf_m=margin))
        map_predictions[name]=pred
    domains['real_map44_replay']={name:metrics([r['accepted'] for r in p],[r['passed'] for r in rows])
        for name,p in map_predictions.items()}
    result=dict(evidence_label='frozen_parameter_retrospective_replay_not_new_simulation_or_fresh_validation',
        methods=METHODS,domains=domains,parameters_changed=False,production_changed=False,
        limits='Different protocols are separate. Step tracking labels do not certify physical limits; map replay does not replan or execute new paths.')
    write(OUT/'retrospective_result.json',result);write(OUT/'real_map_predictions.json',map_predictions)
    print(json.dumps(result,indent=2))


def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'PROTOCOL.json').exists()
    parent=json.loads((HISTORY/'wrench_validation/plan.json').read_text());scope=dict(parent['scope'])
    scope.update(force_reference='inertial force distributed by dynamic link masses;free couple on base_link;total wrench checked',
        parameters_frozen=METHODS,selection_rule='confirmation only; no optimization or validation-based parameter updates',
        cases_selection='32 frozen prospective stratified cases;16 targeted repeats;16 longer-hold diagnostics;reported separately',
        decision='report paired coverage and false acceptance with severity;no automatic production update',
        resources='one local CPU headless Gazebo;4flat+32new+16repeat+16extended; noGPU/training/production changes')
    rng=np.random.default_rng(20261102)
    pool=[dict(angle_deg=float(a),heading_plane_deg=float(h))
          for a in np.arange(25.125,43.126,.5) for h in np.arange(6.25,360.,15.)]
    old=np.array(predict(pool,METHODS['conservative']));new=np.array(predict(pool,METHODS['latest']))
    selected=[]

    def choose(group,condition,low,high,quadrants):
        for q in quadrants:
            choices=[i for i,r in enumerate(pool) if condition[i] and low<=r['angle_deg']<high and
                     q*90<=r['heading_plane_deg']<(q+1)*90]
            assert choices,(group,low,high,q)
            i=int(rng.choice(choices));selected.append(dict(pool[i],stratum=group))

    # Both bands contain disagreements in every quadrant at the fixed grid resolution.
    for low,high in [(28.,30.5),(30.5,36.)]:choose('latest_only',new&~old,low,high,range(4))
    choose('conservative_only',old&~new,34.5,42.,range(4))
    choose('common_allow',old&new,25.,28.,[0,2])
    choose('common_reject',~old&~new,41.,44.,[1,3])
    assert len(selected)==16

    def make_cases(poses,stage,repeats=1):
        cases=[dict(r,stage=stage,yaw_moment_sign=sign,repeat=rep) for r in poses
               for sign in [-1,1] for rep in range(repeats)]
        rng.shuffle(cases)
        for name,params in METHODS.items():
            pred=predict(cases,params)
            for r,p in zip(cases,pred):r.setdefault('predictions',{})[name]=bool(p)
        return cases

    expanded=json.loads((EXPANDED/'validation/trials.json').read_text())['trials']
    frozen=json.loads((EXPANDED/'frozen_selection.json').read_text())['validation_predictions']
    old_pred=[r['predictions']['incumbent_15_8_13p2'] for r in expanded]
    new_pred=[r['accepted'] for r in frozen]
    fp=next(r for r,n in zip(expanded,new_pred) if n and not r['passed'])
    gain=max([r for r,o,n in zip(expanded,old_pred,new_pred) if n and not o and r['passed']],key=lambda r:r['max_loaded_drift_m'])
    common=max([r for r,o,n in zip(expanded,old_pred,new_pred) if n and o and r['passed']],key=lambda r:r['max_loaded_drift_m'])
    historical=[]
    for path in [HISTORY/'wrench_validation/trials.json',HISTORY/'axis_cap_validation/trials.json']:
        historical +=[r for r in json.loads(path.read_text())['trials'] if r['stage']=='validation']
    hp_old=predict(historical,METHODS['conservative']);hp_new=predict(historical,METHODS['latest'])
    loss=max([r for r,o,n in zip(historical,hp_old,hp_new) if o and not n and r['passed']],key=lambda r:r['max_loaded_drift_m'])
    probes=[dict(angle_deg=r['angle_deg'],heading_plane_deg=r['heading_plane_deg'],stratum=name)
        for name,r in [('known_FP',fp),('known_gain_TP',gain),('known_lost_TP',loss),('common_TP',common)]]
    flats=[dict(c,predictions={name:True for name in METHODS}) for c in parent['cases'][:4]]
    datasets=[('confirm',flats+make_cases(selected,'prospective_confirmation'),3.),
              ('repeat',make_cases(probes,'targeted_repeat',2),3.),
              ('extended',make_cases(probes,'extended_hold_diagnostic',2),10.)]
    for name,cases,hold in datasets:
        dest=OUT/name;dest.mkdir(exist_ok=False)
        write(dest/'plan.json',dict(scope=dict(scope,hold_s=hold,evidence_label=name+'_frozen_parameter_diagnostic_not_final'),
            theory=parent['theory'],cases=cases))
        shutil.copy2(HISTORY/'wrench_validation/source_robot.urdf',dest/'source_robot.urdf')
    write(OUT/'PROTOCOL.json',dict(prepared_local=datetime.now().astimezone().isoformat(),
        parameters=METHODS,no_fitting=True,primary_new_cases=32,flat_preflights=4,
        targeted_repeats=16,extended_hold_cases=16,extended_hold_s=10.,
        primary_strata=dict(latest_only=16,conservative_only=8,common_allow=4,common_reject=4),
        known_probes=probes,resources='one local CPU Gazebo;68 total measurements;no GPU/training/production changes',
        separation='Report32 prospective cases,16 targeted repeats and16 longer-hold diagnostics separately;do not pool labels/time horizons',
        authorization_status='prepared only;new physical measurements require explicit approval of this scope'))
    script=(ROOT/'scripts/run_hab_expanded_selection_20261030.sh').read_text()
    start=script.index('for hab_phase in development validation; do')
    end=script.index('    hab_phase_dir=',start)
    script=script[:start]+'for hab_phase in confirm repeat extended; do\n'+script[end:]
    script=script.replace('hab_expanded_selection_20261030','hab_latest_confirmation_20261030')
    script=script.replace('mpt-hab-expanded-$hab_phase-20261030-','mpt-hab-latest-$hab_phase-20261030-')
    script=script[:script.rindex('env LD_LIBRARY_PATH=')]
    (ROOT/'scripts/run_hab_latest_confirmation_20261030.sh').write_text(script)
    print(json.dumps(dict(new32_poses=selected,targeted_probes=probes,total_measurements=68),indent=2))


def review():
    result=json.loads((OUT/'retrospective_result.json').read_text())
    protocol=json.loads((OUT/'PROTOCOL.json').read_text())
    rows=json.loads((EXPANDED/'validation/trials.json').read_text())['trials']
    pred={name:predict(rows,params) for name,params in METHODS.items()}
    diagnostics=[]
    for row,accepted in zip(rows,pred['latest']):
        if not accepted or row['passed']:continue
        samples=json.loads((EXPANDED/'validation'/row['raw_file']).read_text())['samples']
        tail=[s for s in samples if s['t_sim']>=samples[-1]['t_sim']-1.]
        times=np.array([s['t_sim'] for s in tail])
        slopes=[float(np.polyfit(times,[s[k] for s in tail],1)[0]) for k in ['x_local','y_local']]
        diagnostics.append(dict(angle_deg=row['angle_deg'],heading_plane_deg=row['heading_plane_deg'],
            yaw_moment_sign=row['yaw_moment_sign'],max_loaded_drift_m=row['max_loaded_drift_m'],
            last_second_mean_sliding_speed_mps=math.hypot(*slopes),terminal_speed_mps=row['terminal_speed_mps'],
            max_plane_relative_tilt_deg=row['max_plane_relative_tilt_deg'],failure_reasons=row['failure_reasons']))
    strata={}
    for label,mask in [('latest_only',[n and not o for n,o in zip(pred['latest'],pred['conservative'])]),
                       ('conservative_only',[o and not n for n,o in zip(pred['latest'],pred['conservative'])]),
                       ('common_allow',[n and o for n,o in zip(pred['latest'],pred['conservative'])]),
                       ('common_reject',[not n and not o for n,o in zip(pred['latest'],pred['conservative'])])]:
        group=[r for r,include in zip(rows,mask) if include]
        strata[label]=dict(N=len(group),actual_pass=sum(r['passed'] for r in group),
            actual_fail=sum(not r['passed'] for r in group),
            unique_geometries=len({(r['angle_deg'],r['heading_plane_deg']) for r in group}))
    write(OUT/'failure_diagnostics.json',dict(existing_validation_strata=strata,latest_false_accepts=diagnostics,
        limit='Descriptive replay only;original10cm label unchanged;last-second fit does not predict long-hold outcome.'))
    lines=['# 固定参数补充验证（已完成回放；新物理测量尚未启动）','',
        '三组参数依次为原始 15:8:15、保守 15:8:13.2、最新 15:8.8:9.3。所有参数固定，不根据补充验证重新优化。',
        'TP=允许且实际通过；TN=拒绝且实际失败；FP=允许但实际失败；FN=拒绝但实际通过。各批数据的协议不同，分别报告。','',
        '| 数据 | 参数 | TP | TN | FP | FN |','|---|---|---:|---:|---:|---:|']
    for label,methods in result['domains'].items():
        for name,m in methods.items():
            lines.append('| '+label+' | '+':'.join(f'{x:g}' for x in METHODS[name])+' | '+
                         ' | '.join(str(m[k]) for k in ['TP','TN','FP','FN'])+' |')
    lines+=['','真实地图44条为固定路径上的分类回放，没有重新规划或执行。已有数据回放不算新增独立验证。',
        '扩充验证32条包含16个几何姿态，每个姿态两个力矩方向；最新参数的2次FP来自同一几何姿态。',
        '','## 两次新增误放行的严重程度','',
        '| 坡度/朝向 | 力矩符号 | 最大位移cm | 最后1秒净滑移速度cm/s | 末速cm/s |',
        '|---|---:|---:|---:|---:|']
    for d in diagnostics:
        lines.append(f"| {d['angle_deg']}/{d['heading_plane_deg']} | {d['yaw_moment_sign']} | {100*d['max_loaded_drift_m']:.2f} | {100*d['last_second_mean_sliding_speed_mps']:.2f} | {100*d['terminal_speed_mps']:.2f} |")
    lines+=['','原有10cm阈值保持不变。末段滑移只作描述，不能据此断言长时间必然安全或必然失效。',
        '','## 待批准的新增测量','',
        '- 4次平地自检 + 32次全新工况：最新独有允许16、保守独有允许8、共同允许4、共同拒绝4。16个几何姿态各测两个力矩方向。',
        '- 16次定点重复：已知FP、最新增加TP、保守独有TP、共同TP，各测两个力矩方向并重复两遍。',
        '- 16次长时间诊断：相同4种姿态，保持加载时间由3秒增至10秒；单独报告，不修改原判定。',
        '- 共68次，仅一个本机CPU无界面Gazebo；无GPU、训练或生产参数修改。',
        '- 不拟合参数；32次新工况、16次重复和16次长时间结果分别报告。',
        '',f"冻结工况见 PROTOCOL.json 和 confirm/repeat/extended 下的 plan.json。准备时间：{protocol['prepared_local']}。"]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(strata=strata,false_accept_diagnostics=diagnostics),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['replay','prepare','review']);a=parser.parse_args()
    {'replay':replay,'prepare':prepare,'review':review}[a.action]()
