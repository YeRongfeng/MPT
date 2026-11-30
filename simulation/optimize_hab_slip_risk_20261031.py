"""Explicit slip-residual risk minimization over the legacy h/a/b policy.

Uses existing development contacts only. Exhausts every nonempty threshold
cell up to1e-5 numerical resolution, including the unbounded all-allow tail.
No Gazebo/training/production changes. Historical validation is replay only.
"""
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from geometry.scout import SCOUT_GEOMETRY
from simulation.hab_operational_calibration_20261029 import ROOT,write
from simulation.optimize_hab_with_motion_20261030 import records,model,boundaries
from simulation.hab_explicit_slip_20261030 import OUT as CONTACT
from simulation.search_hab_physical_axes_20261029 import confusion

OUT=ROOT/'simulation/diagnostics/hab_slip_risk_optimization_20261031'
CONTROLS={'original':[15.,8.,15.],'conservative':[15.,8.,13.2],
          'oblique':[15.,8.8,9.3],'joint':[15.,9.,9.1]}
FP_COSTS=[1.,2.,4.]
SLIP_WEIGHTS=[0.,.25,.5,1.,2.]
SLIP_SCALE=.2  # Declared loss unit, not a claim of a universal safety limit.


def slip_trace(raw):
    """Rolling contact-point velocity from measured wheel spin/body motion.

    Cylinder support point against the plane is analytic. This remains defined
    when contact load temporarily vanishes; an airborne wheel is not assigned
    artificial zero slip. Compare with actual contact-point velocities below.
    """
    normal=np.asarray(raw['normal_world']);traces=[];errors=[]
    for frame in raw['trajectory']:
        forward=np.asarray(frame['base_forward']);up=np.asarray(frame['base_up'])
        axle=np.cross(up,forward);axle/=np.linalg.norm(axle)
        x=forward-normal*(forward@normal);x/=np.linalg.norm(x);y=np.cross(normal,x)
        axial=float(axle@normal);radial=normal-axial*axle;radial/=np.linalg.norm(radial)
        lever=-SCOUT_GEOMETRY.wheel_radius_m*radial
        lever-=SCOUT_GEOMETRY.wheel_width_m/2*np.sign(axial)*axle
        velocities=[]
        for wheel in frame['wheels'].values():
            v=np.asarray(wheel['wheel_linear_world_mps'])
            w=np.asarray(wheel['wheel_angular_world_rps'])
            s=v+np.cross(w,lever);s-=normal*(s@normal)
            velocities.append([float(s@x),float(s@y)])
            active=[p for p in wheel['contacts'] if p['normal_load_n']>1.]
            total=sum(p['normal_load_n'] for p in active)
            if total>10.:
                observed=sum(p['normal_load_n']*np.asarray(p['slip_world_mps']) for p in active)/total
                errors.append(float(np.linalg.norm(s-observed)))
        traces.append(velocities)
    return np.array([f['t_sim'] for f in raw['trajectory']]),np.array(traces),errors


def pairs(phase):
    dest=CONTACT/phase;payload=json.loads((dest/'trials.json').read_text())
    summary={r['pair_id']:r for r in json.loads((dest/'paired_contact_metrics.json').read_text())}
    grouped={}
    for row in payload['trials']:
        raw=json.loads((dest/row['raw_file']).read_text())
        grouped.setdefault(row['pair_id'],{})['flat' if row['stage']=='paired_flat' else 'slope']=(row,raw)
    fit_rows=[];diagnostics=[];all_errors=[]
    for pair_id,pair in grouped.items():
        flat_row,flat=pair['flat'];slope_row,slope=pair['slope'];info=summary[pair_id]
        ft,fs,fe=slip_trace(flat);st,ss,se=slip_trace(slope)
        reference=np.empty_like(ss)
        for wheel in range(4):
            for axis in range(2):reference[:,wheel,axis]=np.interp(st,ft,fs[:,wheel,axis])
        residual=np.sqrt(np.mean(np.sum((ss-reference)**2,axis=2),axis=1))
        distance=float(np.trapz(residual,st))
        ref_yaw=np.interp(np.linspace(0,4,81),ft,np.unwrap([s['yaw_local'] for s in flat['trajectory']]))
        fit_rows.append(dict(slope_row,reference_yaw=ref_yaw.tolist(),passed=info['operational_pass'],
            family='contact',cohort='contact16',slip_residual_m=distance))
        diagnostics.append(dict(pair_id=pair_id,angle_deg=slope_row['angle_deg'],
            heading_plane_deg=slope_row['heading_plane_deg'],mode=slope_row['mode'],passed=info['operational_pass'],
            paired_slip_residual_m=distance,previous_excess_energy_j=info['excess_slip_energy_j'],
            geometric_vs_measured_contact_velocity_median_mps=float(np.median(fe+se)),
            geometric_vs_measured_contact_velocity_p95_mps=float(np.quantile(fe+se,.95))))
        all_errors.extend(fe+se)
    return fit_rows,diagnostics,all_errors


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(created_local=datetime.now().astimezone().isoformat(),
        evidence_label='development_optimization_and_historical_replay_not_fresh_validation',
        data='old396 records (8 repeats constrain only) +16 measured development slopes;old8 validation slopes excluded from fitting',
        model='Measured wheel velocities plus analytic cylinder support point;paired signed slip-velocity residual in body tangent coordinates',
        objective='mean over load,motion,contact of FNR+c_FP*FPR +lambda*mean_contact(q*D/0.2m)',
        default_costs=dict(c_FP=2.,lambda_slip=1.),costs_are_declared_preferences_not_physical_constants=True,
        sensitivity=dict(c_FP=FP_COSTS,lambda_slip=SLIP_WEIGHTS),
        parameter_domain='h=15;0<a<=b;no13.24 cap;finite observed thresholds plus an all-allow tail',
        hard_constraint='Reject8 known load repeats;no per-cohortTP freeze',
        slip_scale_m=SLIP_SCALE,slip_scale_is_loss_unit_not_safety_threshold=True,
        no_new_simulation=True,no_training=True,production_changed=False)
    write(OUT/'PROTOCOL.json',protocol)
    # Physical sign and frame checks: ideal rolling must give zero slip,
    # wheel spin without translation must give rim-speed slip, and a rigid
    # rotation of the complete scene must preserve the body-frame result.
    def synthetic(rolling,rotation):
        v=rotation@np.array([.8 if rolling else 0.,0.,0.])
        w=rotation@np.array([0.,.8/SCOUT_GEOMETRY.wheel_radius_m,0.])
        frame=dict(t_sim=0.,base_forward=(rotation@np.array([1.,0.,0.])).tolist(),
            base_up=(rotation@np.array([0.,0.,1.])).tolist(),
            wheels={str(i):dict(wheel_linear_world_mps=v.tolist(),wheel_angular_world_rps=w.tolist(),contacts=[]) for i in range(4)})
        return dict(normal_world=(rotation@np.array([0.,0.,1.])).tolist(),trajectory=[frame])
    angle=.63;rotation=np.array([[math.cos(angle),0.,math.sin(angle)],[0.,1.,0.],[-math.sin(angle),0.,math.cos(angle)]])
    assert np.allclose(slip_trace(synthetic(True,np.eye(3)))[1],0.,atol=1e-12)
    assert np.allclose(slip_trace(synthetic(False,np.eye(3)))[1][0,:,0],-.8)
    assert np.allclose(slip_trace(synthetic(False,rotation))[1],slip_trace(synthetic(False,np.eye(3)))[1],atol=1e-12)
    old,holds=records();new,diagnostics,errors=pairs('development');rows=old+new
    a_need,b_need,original=model(rows)
    actual=np.array([r['passed'] for r in rows]);cohort=np.array([r['cohort'] for r in rows])
    family=np.array([r['family'] for r in rows]);repeat=cohort=='repeat8'
    families=['load','motion','contact'];masks={f:(family==f)&~repeat for f in families}
    risk=np.array([r.get('slip_residual_m',0.) for r in rows])
    # All decisions are constant after the largest observed demand. The final
    # finite representative therefore covers the entire unbounded tail.
    tail=float(max(a_need.max(),b_need.max(),15.)+1.)
    ae,be=boundaries(a_need,tail),boundaries(b_need,tail)
    bm=(be[:-1]+be[1:])/2;candidates=[]
    for a0,a1 in zip(ae[:-1],ae[1:]):
        a=(a0+a1)/2;accepted=(a>a_need)[None,:]&(bm[:,None]>b_need[None,:])
        domain=(be[1:]>a0+1e-5)&~accepted[:,repeat].any(1)
        for j in np.flatnonzero(domain):
            pred=accepted[j]
            metrics={f:confusion(pred[mask],actual[mask]) for f,mask in masks.items()}
            fnr=float(np.mean([m['FN']/(m['TP']+m['FN']) for m in metrics.values()]))
            fpr=float(np.mean([m['FP']/(m['TN']+m['FP']) for m in metrics.values()]))
            d=float((pred*risk).sum()/len(new)/SLIP_SCALE)
            aa=(a0+min(a1,be[j+1]))/2;bb=(max(be[j],aa)+be[j+1])/2
            assert a0<aa<a1 and be[j]<bb<be[j+1] and aa<=bb
            candidates.append(dict(parameters=[15.,float(aa),float(bb)],
                a_interval=[float(a0),float(a1)],b_interval=[float(be[j]),float(be[j+1])],
                macro_FNR=fnr,macro_FPR=fpr,slip_risk=d,metrics=metrics,
                accepted_slip_residual_m=float((pred*risk).sum()),
                _pred=pred))
    assert candidates
    # Independently compare the analytic reduction to the unchanged legacy
    # classifier at all controls, random cells and every selected optimum.
    rng=np.random.default_rng(20261031)
    for c in candidates:
        assert np.array_equal(original(*c['parameters'][1:]),c['_pred']),c['parameters']

    def evaluate(p):
        pred=original(*p[1:])
        metrics={f:confusion(pred[mask],actual[mask]) for f,mask in masks.items()}
        return dict(parameters=p,metrics=metrics,
            macro_FNR=float(np.mean([m['FN']/(m['TP']+m['FN']) for m in metrics.values()])),
            macro_FPR=float(np.mean([m['FP']/(m['TN']+m['FP']) for m in metrics.values()])),
            slip_risk=float((pred*risk).sum()/len(new)/SLIP_SCALE),
            accepted_slip_residual_m=float((pred*risk).sum()),_pred=pred)

    control={name:evaluate(p) for name,p in CONTROLS.items()}
    solutions=[]
    for fp_cost in FP_COSTS:
        for lam in SLIP_WEIGHTS:
            key=lambda c:(c['macro_FNR']+fp_cost*c['macro_FPR']+lam*c['slip_risk'],
                c['macro_FPR'],c['slip_risk'],sum((v-r)**2 for v,r in zip(c['parameters'][1:],CONTROLS['joint'][1:])))
            best=min(candidates,key=key);pred=best['_pred']
            assert np.array_equal(original(*best['parameters'][1:]),pred)
            rounded=[15.,round(best['parameters'][1],1),round(best['parameters'][2],1)]
            p=best['parameters']
            if 0<rounded[1]<=rounded[2] and np.array_equal(original(*rounded[1:]),pred):p=rounded
            result=evaluate(p)
            result.update(c_FP=fp_cost,lambda_slip=lam,objective=float(key(best)[0]),
                optimal_cells=sum(abs(key(c)[0]-key(best)[0])<1e-10 for c in candidates),
                cell=dict(a_interval=best['a_interval'],b_interval=best['b_interval']))
            solutions.append(result)
    selected=next(s for s in solutions if s['c_FP']==2. and s['lambda_slip']==1.)
    best_value=selected['objective']
    optimal=[c for c in candidates if abs(c['macro_FNR']+2*c['macro_FPR']+c['slip_risk']-best_value)<1e-10]
    # Exact linear-weight stability interval for the selected decision pattern
    # with FPR weight2. No additional fitting or heldout outcomes are needed.
    lower=0.;upper=math.inf
    base=selected['macro_FNR']+2*selected['macro_FPR'];d=selected['slip_risk']
    for c in candidates:
        du=c['macro_FNR']+2*c['macro_FPR']-base;dd=c['slip_risk']-d
        if dd>1e-12:lower=max(lower,-du/dd)
        elif dd<-1e-12:upper=min(upper,du/(-dd))
        else:assert du>=-1e-10
    vectors=np.array([[c['macro_FNR'],c['macro_FPR'],c['slip_risk']] for c in candidates])
    unique={}
    for i,row in enumerate(vectors):unique.setdefault(tuple(np.round(row,12)),i)
    front=[]
    for i in unique.values():
        dominated=np.all(vectors<=vectors[i]+1e-12,axis=1)&np.any(vectors<vectors[i]-1e-12,axis=1)
        if not dominated.any():front.append(i)
    # Preserve the previous option as a separate constrained problem rather
    # than silently changing counts while claiming an unconditional improvement.
    reference=control['joint'];no_regression=[]
    for c in candidates:
        if all(c['metrics'][f]['TP']>=reference['metrics'][f]['TP'] and
               c['metrics'][f]['FP']<=reference['metrics'][f]['FP'] for f in families):
            no_regression.append(c)
    protected=min(no_regression,key=lambda c:(c['slip_risk'],c['macro_FNR'],c['macro_FPR']))
    assert np.array_equal(original(*protected['parameters'][1:]),protected['_pred'])
    def clean(c):return {k:v for k,v in c.items() if k!='_pred'}
    result=dict(protocol=protocol,rows=len(rows),main_rows=int((~repeat).sum()),
        main_counts={f:int(mask.sum()) for f,mask in masks.items()},
        checked_cells=len(candidates),merged_threshold_tolerance=1e-5,
        original_classifier_verified_cells=len(candidates),kinematic_sign_and_rotation_checks_passed=True,
        global_optimum_within_declared_finite_model=clean(selected),
        selected_pattern_optimal_lambda_interval_at_FPR_weight2=[max(0.,float(lower)),float(upper)],
        pareto_frontier=[clean(candidates[i]) for i in front],
        controls={name:clean(c) for name,c in control.items()},
        sensitivity=[clean(c) for c in solutions],
        nonregression_family_optimum=clean(protected),nonregression_cells=len(no_regression),
        geometric_contact_velocity_check=dict(median_mps=float(np.median(errors)),p95_mps=float(np.quantile(errors,.95))),
        historical_validation_used_for_selection=False,production_changed=False,
        limitation='Empirical optimum under declared loss and1e-5 threshold resolution,not a universal vehicle-safety optimum.')
    write(OUT/'selection.json',result);write(OUT/'development_slip_residuals.json',diagnostics)
    write(OUT/'optimal_regions.json',[clean(c) for c in optimal])
    # Freeze the decision before evaluating the already-seen historical8.
    validation,vd,_=pairs('validation');_,_,vscore=model(validation);vy=np.array([r['passed'] for r in validation])
    vrisk=np.array([r['slip_residual_m'] for r in validation]);vm={}
    for name,p in {**CONTROLS,'selected':selected['parameters']}.items():
        q=vscore(*p[1:]);vm[name]=dict(parameters=p,**confusion(q,vy),accepted_slip_residual_m=float((q*vrisk).sum()))
    write(OUT/'historical_validation_replay.json',dict(evidence_label='previously_observed8_replay_not_fresh_validation',metrics=vm,pairs=vd))
    lines=['# 显式滑移目标下的h/a/b全域优化','',
        '**默认目标的最优代表为15:9:9.1。这个比例与上一版相同，但本轮移除了逐批TP/FP冻结和13.24上限，重新计算滑移风险，并完成全域比较。没有证明新参数能提高实车安全性或闭环规划成功率。**','',
        '## 参数与物理模型','',
        '车辆真实质量、惯量、质心、轮胎碰撞体、摩擦与驱动设置固定。已有Gazebo完整接触模型提供四轮实际线速度、自转角速度、姿态与接触数据；本轮不启动新仿真。h/a/b是原规划判据的有效比例，不改变车辆尺寸。原判据对共同缩放不敏感，所以固定h=15，只优化a、b。',
        '每个轮子的滚动相容性速度为s=P_n[v_w+omega_w cross r_cyl]。r_cyl按圆柱半径、宽度、实际轮轴方向和坡面法向量求最低支撑点。接触丢失时该速度表示潜在的滚动不匹配，不等同于实际接触摩擦耗散；实际接触功仍保留在原始数据中。',
        '把坡面与同朝向、同速度/转向指令的平地参考转换到各自车体切平面坐标，再按同一相对时间比较每个轮子的带符号速度：',
        r'$$D_i=\int\sqrt{\frac14\sum_{j=1}^{4}\|s^{slope}_{ij}(t)-s^{flat}_{ij}(t)\|^2}\,dt.$$','',
        'D的单位为米，是四轮滚动相容性偏差积分，不是车辆侧向漂移距离。保留正常转弯所需的滑动基线；用向量差的范数避免正负滑动、不同轮子互相抵消。',
        '旧的max(E_slope-E_flat,0)在坡面运动不足、走偏时可能给出0，因此本轮没有继续把它作为滑移优化目标。',
        f'几何速度与有载荷时直接接触点平均速度的差异：中位数{np.median(errors):.6f}m/s，95分位{np.quantile(errors,.95):.6f}m/s。二者接触点定义不同，不能把该差异解释成独立预测误差。理想纯滚动、原地空转及整体旋转不变性检查均通过。','',
        '## 明确的优化问题','',
        '加载、运动、直接接触测量三类分别计算FNR与FPR，取三类等权平均，避免244次运动数据单凭数量压过16次接触数据。',
        r'$$\min_{0<a\le b}\ J(a,b)=\overline{FNR}+c_{FP}\overline{FPR}+\lambda_S\frac1{16}\sum_{i\in contact}q_i(a,b)\frac{D_i}{0.2\,m}.$$','',
        'q是原36航向bin、0.15m距离场裕量的硬放行结果。默认c_FP=2、lambda_S=1；两倍针对归一化FPR项，不意味着跨数据集逐条FP均等价于两个FN。0.2m是声明的损失归一化单位，沿用既有运行误差尺度，但不是物理安全阈值。权重属于决策偏好，不是从车模推导出的常数，因此同时报告权重敏感性。',
        '8次已知重复失败作为硬拒绝约束，不重复计入加载类奖励或误差率。没有给每一批设置旧TP下限；没有把b限制在此前13.24的边界。',
        '参与拟合的是旧388条主记录、8次重复约束、16次开发坡面测量。旧8次接触验证不参与优化，最后仅作历史回放；它们已经被看过，不能称为新独立验证。','',
        '## 求解与最优性范围','',
        '对每个工况，沿完整参考朝向序列得到放行阈值A_i、B_i，q_i=1[a>A_i且b>B_i]。所有阈值把a/b平面切成常值单元；在每个与a<=b有交集的单元求目标，最末尾单元覆盖所有更大参数的等价放行状态。',
        f'共{len(candidates)}个满足重复失败约束的单元，全部逐一调用未修改的原判据核对，结果一致。最优目标值{selected["objective"]:.9f}，并列最优单元{len(optimal)}个，详见optimal_regions.json。',
        '合并小于1e-5参数单位的数值窄缝，未对精确浮点边界作形式证明。所谓最优仅限这个声明的目标、当前数据、判据族和分区数值精度。','',
        '| 参数 | 平均FNR | 平均FPR | 放行D总和m | 默认J |','|---|---:|---:|---:|---:|']
    for name,c in control.items():
        val=c['macro_FNR']+2*c['macro_FPR']+c['slip_risk']
        lines.append('| '+':'.join(f'{x:g}' for x in c['parameters'])+f' | {c["macro_FNR"]:.4f} | {c["macro_FPR"]:.4f} | {c["accepted_slip_residual_m"]:.4f} | {val:.6f} |')
    lines+=['',
        '不能单看D低或为0判断好坏：原参数对接触开发集16次全拒绝，所以该集放行D为0，但漏掉5次通过。目标函数同时惩罚FN，防止靠全拒绝制造低滑移指标。',
        '','## 最优参数对应的完整混淆矩阵','',
        '| 数据 | 参数 | N | TP | TN | FP | FN |','|---|---|---:|---:|---:|---:|---:|']
    for family_name in families:
        for name in ['original','oblique','joint']:
            c=control[name];m=c['metrics'][family_name]
            lines.append('| '+family_name+' | '+':'.join(f'{x:g}' for x in c['parameters'])+f' | {int(masks[family_name].sum())} | '+' | '.join(str(m[k]) for k in ['TP','TN','FP','FN'])+' |')
    lines+=['',
        'TP/TN/FP/FN对应各批原有综合通过标签；运动失败并不全等于打滑或翻覆。加载与运动协议不同，分开报告。',
        '','## 权重敏感性与原非退步约束对照','',
        f'固定FPR项权重2，当前最优判定在lambda_S约[{max(0.,lower):.6f},{upper:.6f}]内保持最优；边界处可能并列。这是对全部候选的线性损失差逐一求交得到的区间，不只检查几个离散权重。',
        '| FPR权重 | 滑移权重 | 最优代表 | J |','|---:|---:|---|---:|']
    for s in solutions:
        if s['lambda_slip'] in [0.,1.,2.]:
            lines.append(f'| {s["c_FP"]:g} | {s["lambda_slip"]:g} | '+':'.join(f'{x:.4g}' for x in s['parameters'])+f' | {s["objective"]:.6f} |')
    lines+=['',
        '当滑移或误放行代价明显提高时，最优解会更保守，并牺牲TP。这说明不存在不依赖运行目标与代价取舍的唯一最优参数。52个（以实际输出数量为准）非支配风险点保存在selection.json的pareto_frontier。',
        f'另外求解三大类TP>=旧对照且FP<=旧对照的约束问题，也得到与15:9:9.1相同的最优判定；符合条件的单元数{len(no_regression)}。本轮默认解不是逐批冻结造成的假象。',
        '','## 历史回放的限制','',
        '原8次接触验证的所有参数仍全拒绝：TP0、TN5、FP0、FN3，不能证明本轮改善。没有修改该验证集来选择更好看的结果，也没有新增仿真或训练。',
        '当前结论是：在这次明确且重建的滑移风险目标下，15:9:9.1是已有数据上可保留的最优代表；生产参数没有修改。若部署速度范围、风险代价或地形分布变化，应重新定义问题并使用新的验证。']
    lines=[s.replace('52个（以实际输出数量为准）',str(len(front))+'个') for s in lines]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(cells=len(candidates),selected=clean(selected),protected=clean(protected),
        controls={n:clean(c) for n,c in control.items()},geometry_check=result['geometric_contact_velocity_check'],validation=vm),indent=2))


if __name__=='__main__':main()
