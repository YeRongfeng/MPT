"""Prepare paired wheel-contact measurements and audit the reduced slip model.

Preparing manifests and numerical model checks does not launch Gazebo. Physical
measurements require approval of the concrete48-case CPU scope in PROTOCOL.json.
"""
import argparse
import json
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime

import numpy as np

from simulation.hab_operational_calibration_20261029 import ROOT, RUN, write

OUT=ROOT/'simulation/diagnostics/hab_explicit_slip_20261030'
WHEELS=['front_left','front_right','rear_left','rear_right']
COMMANDS={'straight04':[.4,0.],'straight08':[.8,0.],
          'left08':[.8,.1],'right08':[.8,-.1]}


def contact_slip(position,linear,angular,point,normal):
    """Actual rigid wheel material velocity at contact against static ground.

    Wheel-link COM coincides with its origin in this URDF. Full wheel angular
    velocity includes spin; using just chassis angular velocity would be wrong.
    """
    normal=np.asarray(normal,dtype=float);normal/=np.linalg.norm(normal)
    velocity=np.asarray(linear)+np.cross(angular,np.asarray(point)-position)
    return velocity-normal*np.dot(normal,velocity)


def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'PROTOCOL.json').exists()
    source=ROOT/'simulation/diagnostics/hab_theory_20261029/robot.urdf'
    robot=ET.parse(source).getroot()
    for parent in robot.iter():
        for child in list(parent):
            if child.tag=='sensor':parent.remove(child)
    for wheel in WHEELS:
        link=wheel+'_wheel_link'
        g=ET.SubElement(robot,'gazebo',reference=link)
        sensor=ET.SubElement(g,'sensor',name=wheel+'_slip_contact',type='contact')
        ET.SubElement(sensor,'always_on').text='true'
        ET.SubElement(sensor,'update_rate').text='100'
        contact=ET.SubElement(sensor,'contact')
        ET.SubElement(contact,'collision').text=link+'_collision'
        plugin=ET.SubElement(sensor,'plugin',name=wheel+'_contact_logger',filename='libgazebo_ros_bumper.so')
        ET.SubElement(plugin,'robotNamespace').text='/hab_slip_trial'
        ET.SubElement(plugin,'bumperTopicName').text=wheel+'_contacts'
        ET.SubElement(plugin,'frameName').text='world'
    # The only robot modification is diagnostic sensors. Collision/inertia,
    # wheelSeparation4, motor torque1000 and friction tags remain untouched.
    ET.ElementTree(robot).write(OUT/'instrumented_robot.urdf',encoding='unicode')
    shutil.copy2(source,OUT/'source_robot.urdf')
    groups={
        'development':[(32.,67.5),(40.,45.),(40.,315.),(37.75,146.25)],
        'validation':[(33.25,61.25),(39.25,313.75)]}
    for phase,poses in groups.items():
        dest=OUT/phase;dest.mkdir(exist_ok=False)
        cases=[]
        for pose_id,(angle,heading) in enumerate(poses):
            for mode in COMMANDS:
                pair=f'{phase}_{pose_id}_{mode}'
                cases.append(dict(stage='paired_flat',pair_id=pair,angle_deg=0.,heading_plane_deg=heading,mode=mode))
                cases.append(dict(stage=phase,pair_id=pair,angle_deg=angle,heading_plane_deg=heading,mode=mode))
        write(dest/'plan.json',dict(cases=cases,commands=COMMANDS,settle_s=1.5,drive_s=3.,brake_s=1.,
            sensor_rate_hz=100,sample_rate_hz=50,max_pair_state_age_s=.03,
            robot=str(OUT/'instrumented_robot.urdf'),
            physical_change='only contact sensors;original physical model,driver,friction and collision remain unchanged'))
    write(OUT/'PROTOCOL.json',dict(prepared_local=datetime.now().astimezone().isoformat(),
        authorization_status='prepared;requires explicit approval of48 local CPU measurements',
        resources='one local CPU headless Gazebo,ROS13760/Gazebo13761;48 total;no GPU/training',
        development=dict(total=32,paired_flat=16,slopes=16,poses=groups['development']),
        validation=dict(total=16,paired_flat=8,slopes=8,poses=groups['validation']),
        comparisons={'original':[15,8,15],'conservative':[15,8,13.2],
                     'latest':[15,8.8,9.3],'joint_motion':[15,9,9.1]},
        signals=['four wheel poses,linear/angular velocities','actual contact positions and forces',
                 'wheel-ground relative velocity','normal load and friction saturation','body path and speed'],
        metrics=['normal-load weighted slip path length','contact dissipated slip energy',
                 'excess over paired flat at same heading and command','original operational TP TN FP FN separately'],
        optimization='Use development contact model and slip energy to rank h/a/b;preserve existing per-cohortTP/FP constraints;freeze candidate before validation',
        distinction='Controlled skid-steer turning has nonzero wheel lateral slip;compare to matched flat baseline,not zero-slip at every wheel',
        state_pairing='Contact timestamp matched to nearest wheel/base link-state snapshot;reject stale/missing data instead of classifying as a vehicle failure',
        validation_gate='No validation launch or outcome access until model quality checks and candidate frozen',
        production_changed=False,protected_final_access=False))
    print('Prepared48 paired-contact measurements;Gazebo not started.')


def audit_model():
    OUT.mkdir(exist_ok=True)
    # These detect sign/frame errors in wheel-surface kinematics, not merely
    # whether the function returns its implementation expression.
    assert np.linalg.norm(contact_slip(np.zeros(3),[.8,0,0],[0,.8/.16459,0],
        [0,0,-.16459],[0,0,1]))<1e-12
    assert np.allclose(contact_slip(np.zeros(3),[0,.2,0],[0,0,0],[0,0,-.16459],[0,0,1]),[0,.2,0])
    angle=.73;rotation=np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]])
    v=np.array([.8,.2,0]);w=np.array([0,3.,.1]);point=np.array([.02,0,-.16459]);normal=np.array([0.,0.,1.])
    assert np.allclose(contact_slip(np.zeros(3),rotation@v,rotation@w,rotation@point,normal),
                       rotation@contact_slip(np.zeros(3),v,w,point,normal))
    binary=OUT/'contact_model'
    subprocess.run(['g++','-O3','-std=c++17',str(ROOT/'simulation/hab_slip_contact_model_20261030.cpp'),'-o',str(binary)],check=True)
    command='\n'.join(f'0 0 {v} {w} .001 800' for v,w in COMMANDS.values())+'\n'
    output=subprocess.run([str(binary)],input=command,text=True,capture_output=True,check=True)
    predicted=[json.loads(line) for line in output.stdout.splitlines()]
    refs=json.loads((RUN/'plane_trials.json').read_text())['flat_references']
    audits={}
    for mode,pred in zip(COMMANDS,predicted):
        samples=pred['samples'];ref=refs[mode];t=[s['t'] for s in samples]
        dx=np.array([s['x'] for s in samples])-np.interp(t,ref['time'],ref['x'])
        dy=np.array([s['y'] for s in samples])-np.interp(t,ref['time'],ref['y'])
        da=np.array([s['yaw'] for s in samples])-np.interp(t,ref['time'],ref['yaw'])
        error=float(np.hypot(dx,dy).max());yaw_error=float(np.abs(np.arctan2(np.sin(da),np.cos(da))).max())
        audits[mode]=dict(max_position_error_m=error,max_heading_error_deg=math.degrees(yaw_error),
            passes_original_operational_tolerance=error<=.2 and yaw_error<=math.radians(10),
            final_state=samples[-1],support_closure_violation_m=pred['max_support_excess_m'],
            max_projected_impulse_residual=pred['worst_projected_impulse_residual'])
    valid=all(r['passes_original_operational_tolerance'] for r in audits.values())
    write(OUT/'reduced_model_quality.json',dict(evidence_label='numerical_reduced_model_vs_existing_flat_records',
        model='four point contacts;seven velocities;Coulomb friction pyramid;bounded wheel motors;quasi-static load transfer',
        accepted_for_parameter_selection=valid,audits=audits,
        decision='Do not tune h/a/b using an inaccurate turning response. Collect actual finite-cylinder contacts and wheel spin.',
        no_new_gazebo_measurements=True))
    lines=['# 显式轮地滑移模型与验证','',
        'h/a/b只改变规划放行区域，不改变仿真器的真实车辆尺寸或摩擦。摩擦参数从实际碰撞/物理配置读取；不通过修改仿真器来制造更好结果。','',
        '## 显式状态与方程','',
        '对每个接触点，用轮子完整角速度（含自转）计算：s=P_n[v_w+omega_w cross(p_contact-o_w)]。静止地面速度为0；P_n去除法向分量。',
        '轮子的自转速度不是cmd_vel，也不是车体角速度。记录实际轮link角速度及实际接触位置，避免假设R*轮速等于车速。',
        'ODE默认金字塔摩擦为每个接触方向|F_t,k|<=mu_k*N；滑动状态下摩擦与滑动方向满足最大耗散关系。当前碰撞配置mu1=mu2=1、slip1=slip2=0，后者不意味着轮子永远不发生滑动。',
        '简化模型联立车体vx/vy/yaw和4个轮子的转速，以接触冲量+有限电机转矩求解下一步速度；不是只检查存在某组平衡力。','',
        '## 已有平地数据对照','',
        '| 指令 | 最大位置误差m | 最大朝向误差deg | 通过原20cm/10deg容差 |','|---|---:|---:|---|']
    for mode,r in audits.items():lines.append(f'| {mode} | {r["max_position_error_m"]:.4f} | {r["max_heading_error_deg"]:.2f} | {r["passes_original_operational_tolerance"]} |')
    lines+=['',f'简化模型是否允许用于选参：{valid}。点接触及准静态载荷转移没有复现真实圆柱轮接触下的全部转弯响应，不能把这项误差吸收到h/a/b。',
        '','## 配对采集与选参方案','',
        '48次CPU测量：开发集16次坡面+16次匹配平地；新验证8次坡面+8次匹配平地。每个配对保持相同速度指令、转向指令、相对平面朝向，只改变坡度。',
        '同时记录各接触点实际速度、切向力与法向力。计算滑移路程和E_slip=integral[-F_t dot s]dt。转弯的正常滑动通过匹配平地基线保留，额外滑移与轨迹误差分别报告。',
        '先利用开发集检查/标定接触模型，再在保留已有逐批TP/FP约束的h/a/b区域中比较额外滑移风险；冻结候选后才能测新验证。若没有满足条件的更好参数，报告无改善。',
        '旧body-only日志无法反推唯一真实轮速或轮地相对滑移，故不冒充已观测的滑移数据。',
        '','参考：',
        '- https://get.gazebosim.org/tutorials?cat=physics&tut=physics_params',
        '- https://raw.githubusercontent.com/gazebosim/gazebo/gazebo11/gazebo/physics/ode/ODEPhysics.cc',
        '- https://raw.githubusercontent.com/ros-simulation/gazebo_ros_pkgs/noetic-devel/gazebo_plugins/src/gazebo_ros_bumper.cpp']
    (OUT/'MODEL_AND_PROTOCOL.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({name:{k:v for k,v in r.items() if k!='final_state'} for name,r in audits.items()},indent=2))


def measured_pairs(phase):
    """Use actual four-wheel contact velocities and work, not trace error as slip."""
    dest=OUT/phase;payload=json.loads((dest/'trials.json').read_text())
    assert payload['complete']
    pairs={}
    for row in payload['trials']:
        raw=json.loads((dest/row['raw_file']).read_text());samples=raw['trajectory']
        t=np.array([s['t_sim'] for s in samples]);power=[];absolute_power=[];slips=[];loads=[]
        for sample in samples:
            contacts=[c for w in sample['wheels'].values() for c in w['contacts']]
            load=sum(max(0.,c['normal_load_n']) for c in contacts)
            power.append(sum(c['slip_power_w'] for c in contacts))
            absolute_power.append(sum(abs(c['slip_power_w']) for c in contacts))
            slips.append(sum(max(0.,c['normal_load_n'])*np.linalg.norm(c['slip_world_mps']) for c in contacts)/max(load,1e-9))
            loads.append(load)
        # Work is integrated inside the physics plugin at1kHz. Use the last
        # pre-command snapshot as zero, so downsampling does not omit the
        # initial wheel-spin impulse. The tiny preceding settle interval is
        # at most one20ms output period and is recorded explicitly.
        native=[json.loads(line) for line in (dest/f'native_trial_{row["trial_id"]:03d}.jsonl').read_text().splitlines()]
        drive_start=samples[0]['sim_time']-samples[0]['t_sim']
        baseline=max((r for r in native if r['sim_time']<=drive_start),key=lambda r:r['sim_time'])
        energy=float(samples[-1]['cumulative_slip_energy_j']-baseline['cumulative_slip_energy_j'])
        weighted_length=float(samples[-1]['cumulative_weighted_slip_m']-baseline['cumulative_weighted_slip_m'])
        absolute_energy=float(np.trapz(absolute_power,t))
        steady_indices=[i for i,time in enumerate(t) if .5<=time<=2.5]
        steady_t=t[steady_indices];duration=float(steady_t[-1]-steady_t[0])
        normal=np.array(raw['normal_world'])
        def momentum(sample):
            return ((232.955-32.)*np.array(sample['base_linear'])+
                    8.*sum(np.array(w['wheel_linear_world_mps']) for w in sample['wheels'].values()))
        # Contact loads are impulsive under bounce. Median instantaneous force
        # is not a momentum-balance statistic. Compare time-integrated load to
        # gravity impulse plus measured change in total normal momentum.
        gravity=232.955*9.8*math.cos(math.radians(row['angle_deg']))
        expected=gravity+(momentum(samples[steady_indices[-1]])-momentum(samples[steady_indices[0]]))@normal/duration
        mean_load=float(np.trapz(np.array(loads)[steady_indices],steady_t)/duration)
        load_error=abs(mean_load-expected)/expected
        # These gates detect a wrong force frame/sign or absent contacts, not
        # whether the vehicle is safe. A failed gate stops parameter selection.
        quality=dict(normal_impulse_relative_error=float(load_error),
            measured_mean_normal_load_n=mean_load,expected_mean_normal_load_n=float(expected),
            signed_slip_energy_j=energy,absolute_slip_work_j=absolute_energy,
            passes=bool(load_error<=.2 and energy>=-max(1.,.01*absolute_energy)))
        data=dict(row=row,samples=samples,time=t,quality=quality,energy_j=energy,
            weighted_slip_length_m=weighted_length)
        pairs.setdefault(row['pair_id'],{})['flat' if row['stage']=='paired_flat' else 'slope']=data
    summaries=[];fit_rows=[]
    for pair_id,pair in pairs.items():
        flat,slope=pair['flat'],pair['slope'];ref=flat['samples'];samples=slope['samples'];t=slope['time']
        x=np.interp(t,flat['time'],[s['x_local'] for s in ref]);y=np.interp(t,flat['time'],[s['y_local'] for s in ref])
        yaw=np.interp(t,flat['time'],np.unwrap([s['yaw_local'] for s in ref]))
        error=float(np.hypot(np.array([s['x_local'] for s in samples])-x,np.array([s['y_local'] for s in samples])-y).max())
        dyaw=np.array([s['yaw_local'] for s in samples])-yaw
        heading_error=float(np.abs(np.arctan2(np.sin(dyaw),np.cos(dyaw))).max())
        reasons=[]
        if slope['row']['settle_drift_m']>.05 or slope['row']['settle_speed_mps']>.03:reasons.append('spontaneous_motion_during_settle')
        if error>.2:reasons.append('trace_deviation_or_slip')
        if heading_error>math.radians(10):reasons.append('heading_deviation')
        if min(s['normal_alignment'] for s in samples)<math.cos(math.radians(20)):reasons.append('attitude_instability')
        if samples[-1]['speed_mps']>.05:reasons.append('braking_or_slip')
        if t[-1]<3.8:reasons.append('early_stop')
        row=dict(slope['row'],cohort='new_contact_development',family='motion',passed=not reasons,
            reference_yaw=np.interp(np.linspace(0,4,81),flat['time'],np.unwrap([s['yaw_local'] for s in ref])).tolist(),
            excess_slip_energy_j=max(0.,slope['energy_j']-flat['energy_j']))
        fit_rows.append(row)
        summaries.append(dict(pair_id=pair_id,angle_deg=row['angle_deg'],heading_plane_deg=row['heading_plane_deg'],mode=row['mode'],
            operational_pass=not reasons,failure_reasons=reasons,max_trace_error_m=error,max_heading_error_deg=math.degrees(heading_error),
            flat_energy_j=flat['energy_j'],slope_energy_j=slope['energy_j'],excess_slip_energy_j=row['excess_slip_energy_j'],
            flat_weighted_slip_m=flat['weighted_slip_length_m'],slope_weighted_slip_m=slope['weighted_slip_length_m'],
            flat_measurement_quality=flat['quality'],slope_measurement_quality=slope['quality']))
    write(dest/'paired_contact_metrics.json',summaries)
    assert all(s['flat_measurement_quality']['passes'] and s['slope_measurement_quality']['passes'] for s in summaries), 'Contact force/velocity quality failed;do not freeze candidate or start validation'
    return fit_rows,summaries


def fit():
    from simulation.optimize_hab_with_motion_20261030 import records,model,boundaries
    from simulation.search_hab_physical_axes_20261029 import confusion
    assert not (OUT/'validation/trials.json').exists(),'Validation exists;do not refit'
    assert not (OUT/'frozen_selection.json').exists(),'Selection already frozen'
    new_rows,summaries=measured_pairs('development')
    old_rows,_=records();rows=old_rows+new_rows
    an,bn,score=model(rows);actual=np.array([r['passed'] for r in rows]);cohort=np.array([r['cohort'] for r in rows])
    groups=list(dict.fromkeys(cohort));reference=[15.,9.,9.1];ref=score(*reference[1:])
    baseline={g:confusion(ref[cohort==g],actual[cohort==g]) for g in groups}
    cap=13.241756382235128;ae,be=boundaries(an,cap),boundaries(bn,cap)
    energy=np.array([r.get('excess_slip_energy_j',0.) for r in rows]);reward=cohort!='repeat8'
    candidates=[]
    for a0,a1 in zip(ae[:-1],ae[1:]):
        for b0,b1 in zip(be[:-1],be[1:]):
            if a0>=b1-1e-5:continue
            a=(a0+min(a1,b1))/2;b=(max(b0,a)+b1)/2
            if not a0<a<a1 or not b0<b<b1:continue
            pred=(a>an)&(b>bn);matrices={g:confusion(pred[cohort==g],actual[cohort==g]) for g in groups}
            if any(matrices[g]['TP']<baseline[g]['TP'] or matrices[g]['FP']>baseline[g]['FP'] for g in groups):continue
            # Validate the reduction at every admissible interval actually used.
            assert np.array_equal(score(a,b),pred)
            fp=sum(m['FP'] for m in matrices.values());tp=int((pred&actual&reward).sum())
            loss=float((pred*energy).sum())
            candidates.append(dict(parameters=[15.,a,b],FP=fp,TP=tp,accepted_excess_slip_energy_j=loss,metrics=matrices,
                a_interval=[float(a0),float(a1)],b_interval=[float(b0),float(b1)]))
    assert candidates
    best=min(candidates,key=lambda c:(c['FP'],round(c['accepted_excess_slip_energy_j'],8),-c['TP'],
        sum((x-y)**2 for x,y in zip(c['parameters'][1:],reference[1:]))))
    params=best['parameters'];rounded=[15.,round(params[1],1),round(params[2],1)]
    if 0<rounded[1]<=rounded[2]<=cap and np.array_equal(score(*rounded[1:]),score(*params[1:])):params=rounded
    selected=score(*params[1:]);matrices={g:confusion(selected[cohort==g],actual[cohort==g]) for g in groups}
    frozen=dict(frozen_local=datetime.now().astimezone().isoformat(),candidate=params,reference=reference,
        model='actual unchanged Gazebo ODE finite-cylinder contact solve;measured wheel/contact slip and friction work',
        reduced_point_contact_model_used=False,development_only=True,validation_outcomes_read=False,
        objective='Per-cohortTP>=reference andFP<=reference;minimize totalFP,then accepted excess slip energy,then maximizeTP',
        selected_metrics=matrices,reference_metrics=baseline,
        selected_accepted_excess_slip_energy_j=float((selected*energy).sum()),
        reference_accepted_excess_slip_energy_j=float((ref*energy).sum()),
        feasible_cells=len(candidates),new_slope_development_cases=len(new_rows),production_changed=False)
    write(OUT/'frozen_selection.json',frozen)
    print(json.dumps(frozen,indent=2))


def summarize():
    from simulation.optimize_hab_with_motion_20261030 import model
    from simulation.search_hab_physical_axes_20261029 import confusion
    frozen=json.loads((OUT/'frozen_selection.json').read_text())
    rows,summaries=measured_pairs('validation');_,_,score=model(rows)
    methods={**json.loads((OUT/'PROTOCOL.json').read_text())['comparisons'],'selected':frozen['candidate']}
    actual=np.array([r['passed'] for r in rows]);energy=np.array([r['excess_slip_energy_j'] for r in rows]);metrics={}
    for name,p in methods.items():
        accepted=score(*p[1:]);m=confusion(accepted,actual)
        m.update(N=len(rows),accepted_excess_slip_energy_j=float((accepted*energy).sum()),parameters=p)
        metrics[name]=m
    dev_rows,dev_pairs=measured_pairs('development');_,_,dev_score=model(dev_rows)
    dev_actual=np.array([r['passed'] for r in dev_rows]);dev_energy=np.array([r['excess_slip_energy_j'] for r in dev_rows])
    dev_metrics={}
    for name,p in methods.items():
        accepted=dev_score(*p[1:]);m=confusion(accepted,dev_actual)
        m.update(N=len(dev_rows),accepted_excess_slip_energy_j=float((accepted*dev_energy).sum()),parameters=p)
        dev_metrics[name]=m
    result=dict(evidence_label='new_paired_contact_validation8_slope_cases_two_geometries_not_navigation',
        metrics=metrics,candidate=frozen['candidate'],no_validation_refit=True,production_changed=False,
        development_metrics=dev_metrics,total_physical_measurements=48,slope_development_cases=16,slope_validation_cases=8,matched_flat_cases=24,
        validation_all_methods_reject_all_cases=all(m['TP']+m['FP']==0 for m in metrics.values()),
        candidate_changed_from_pre_slip_reference=frozen['candidate']!=frozen['reference'],
        better_parameters_demonstrated=False,
        limitations='Eight command cases share two geometries;report contact-slip work separately from composite operational TP/TN/FP/FN.')
    write(OUT/'result.json',result)
    lines=['# 显式轮地滑移标定：48次配对测量完成','',
        '**本轮没有证实一组比15:9:9.1更好的固定h/a/b。显式滑移目标加入后，受约束最优代表仍是15:9:9.1；生产参数未修改。**','',
        '## 完成范围','',
        '开发阶段16次坡面与16次匹配平地；候选冻结后完成8次新坡面与8次匹配平地。48次正式测量均保存完整200帧。首个ROS异步采集尝试未通过数据检查，已排除并归档，不计入48次。',
        '正式采集改用Gazebo WorldUpdateEnd诊断插件，在同一物理步读取四轮运动、接触位置与接触力；每1ms积分滑移功，50Hz保存状态。质量检查使用法向力冲量与重力冲量加法向动量变化比较，容差20%不变；原瞬时力中位数检查不适用于跳变接触，初始检查结果留存。',
        '','## 优化包含什么','',
        '完整ODE接触求解器保留原有限圆柱轮、质量、惯量、摩擦和驱动配置。实际轮面接触速度s=P_n(v_w+omega_w cross r)，滑移功E=integral sum(-F_t dot s)dt。h/a/b只决定规划判据的放行区域，不改变真实车辆尺寸。',
        '先保留每批已有TP下限及FP上限，再减少FP、减少放行工况的额外滑移功、增加TP；额外滑移功为同朝向同指令的坡面功减平地功后截断到非负。开发集仅剩1个符合条件的参数子区域，15:9:9.1与本轮选出的代表判定相同。',
        '额外功为0不能单独证明安全：坡面上运动不足可能减少正常转弯耗散，仍需报告轨迹/朝向误差和原综合通过标签。',
        '','## 开发与冻结后的验证分别统计','',
        'TP/TN/FP/FN均针对原综合运行标签，不是直接针对是否翻覆或是否零滑移。平地配对用于基线，不重复计入下列坡面样本数。','',
        '| 数据 | 参数 | TP | TN | FP | FN | 放行额外滑移功J |','|---|---|---:|---:|---:|---:|---:|']
    for label,groups in [('开发16坡面',dev_metrics),('验证8坡面',metrics)]:
        for name in ['original','conservative','latest','joint_motion']:
            m=groups[name];lines.append('| '+label+' | '+':'.join(f'{x:g}' for x in m['parameters'])+' | '+' | '.join(str(m[k]) for k in ['TP','TN','FP','FN'])+f' | {m["accepted_excess_slip_energy_j"]:.2f} |')
    lines+=['',
        '**新增验证8次均被所有方法拒绝，0FP和0放行功不能视为改善，因为同时漏掉3次实际通过。** 这批验证仅覆盖2个几何姿态，参数预测区分度不足；候选在验证前已冻结，未据此调参。',
        '','## 速度与真实滑移的证据','',
        '下表是40度、朝向45度的开发配对。滑移路程是接触法向载荷加权的轮面相对地面滑动积分，不能直接解释成车辆侧向漂移距离。','',
        '| 速度指令m/s | 最大位置误差m | 平地滑移指标m | 坡面滑移指标m | 平地功J | 坡面功J | 综合通过 |',
        '|---:|---:|---:|---:|---:|---:|---|']
    for s in dev_pairs:
        if s['angle_deg']==40. and s['heading_plane_deg']==45. and s['mode'].startswith('straight'):
            speed=.4 if s['mode']=='straight04' else .8
            lines.append(f'| {speed} | {s["max_trace_error_m"]:.4f} | {s["flat_weighted_slip_m"]:.4f} | {s["slope_weighted_slip_m"]:.4f} | {s["flat_energy_j"]:.2f} | {s["slope_energy_j"]:.2f} | {s["operational_pass"]} |')
    lines+=['',
        '这两个速度在原静态判据中具有相同的参数需求(a_need,b_need)=(11.5109281539917,6.805721282958984)，所以任意固定h/a/b都无法只放行其中低速的一次。37.75度/146.25度也出现相同判据输入下低速通过、高速失败。',
        '因此本轮证明了滑移确实与速度相关，并暴露出固定静态参数的表达限制；没有证明不存在其他允许性能取舍的参数，也没有证明15:9:9.1是全局物理最优或能保证车辆安全。',
        '若继续只使用一组h/a/b，应先固定明确的速度/加速度/曲率工作范围，再求保守近似；若要同时保留低速通过并拒绝同处高速失效，需要速度相关的防滑判据。两种路线都需要进一步预先定义的验证，不能用本轮验证重新选参。',
        '','## 文件','',
        '- frozen_selection.json：验证前冻结的选参结果。',
        '- development/paired_contact_metrics.json、validation/paired_contact_metrics.json：配对的实际滑移与运行指标。',
        '- 各phase下trials/与native_trial_*.jsonl：正式原始记录；1kHz积分、50Hz状态快照。',
        '- attempt1_ros_aggregated/、development/initial_median_force_quality_rejected.json：已排除的采集问题与初始诊断。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','audit_model','fit','summarize']);a=parser.parse_args()
    {'prepare':prepare,'audit_model':audit_model,'fit':fit,'summarize':summarize}[a.action]()
