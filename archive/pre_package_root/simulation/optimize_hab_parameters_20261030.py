"""Solve the finite-partition FP-constrained h/a/b problem on known load data.

The result concerns the current predictor and observed data, not universal
vehicle safety. Critical intervals merge numerical slivers below1e-5 units.
"""
import json
from types import SimpleNamespace

import numpy as np
import torch

from simulation.hab_operational_calibration_20261029 import ROOT,RUN,write
from simulation.search_hab_physical_axes_20261029 import cyclic_sdf,confusion

OUT=ROOT/'simulation/diagnostics/hab_parameter_optimization_20261030'
PARENT=ROOT/'simulation/diagnostics/hab_theory_validation_20261030'


def main():
    OUT.mkdir(exist_ok=True)
    cohorts={}
    for name,path in [('load64',PARENT/'wrench_validation/trials.json'),
                      ('axis16',PARENT/'axis_cap_validation/trials.json'),
                      ('repeat8',PARENT/'wrench_validation/repeats36/trials.json')]:
        payload=json.loads(path.read_text())
        assert payload['complete']
        cohorts[name]=[r for r in payload['trials'] if r['stage']=='validation']
    rows=sum(cohorts.values(),[]);actual=np.array([r['passed'] for r in rows])
    main_positive=np.r_[actual[:80],np.zeros(8,dtype=bool)]
    angles=sorted({r['angle_deg'] for r in rows});angle_index={v:i for i,v in enumerate(angles)}
    nx=torch.tensor(np.sin(np.radians(angles))[:,None],dtype=torch.float32)
    nz=torch.tensor(np.cos(np.radians(angles))[:,None],dtype=torch.float32)
    theta=torch.linspace(-torch.pi,torch.pi,37)[:-1]
    radius=15*torch.tan(torch.atan2(torch.sqrt(nx**2),nz.abs()))
    inverse_angle=torch.atan2(torch.sin(theta)[None,:]/nz,torch.cos(theta)[None,:])
    short=(radius*torch.sin(inverse_angle).abs()).numpy()
    long=(radius*torch.cos(inverse_angle).abs()).numpy()
    alpha=np.radians([r['angle_deg'] for r in rows]);heading=np.radians([r['heading_plane_deg'] for r in rows])
    yaw=np.arctan2(np.sin(heading),np.cos(alpha)*np.cos(heading))
    index=((yaw+np.pi)%(2*np.pi))*36/(2*np.pi);lo=np.floor(index).astype(int)%36;weight=index-np.floor(index)
    ii=np.array([angle_index[r['angle_deg']] for r in rows])
    namespace=dict(torch=torch,np=np)
    exec((RUN/'frozen_legacy_predicate.py').read_text(),namespace)
    cap=json.loads((PARENT/'axis_cap_validation/frozen_candidate.json').read_text())['max_edge_h15_exact']
    tolerance=1e-5

    def boundaries(values):
        values=sorted([0.,cap]+[float(v) for v in values.ravel() if tolerance<v<cap-tolerance])
        merged=[values[0]]
        for v in values[1:]:
            if v-merged[-1]>tolerance:merged.append(v)
        if merged[-1]<cap:merged.append(cap)
        return merged

    a_edges=boundaries(short);b_edges=boundaries(long)
    cache={};evaluations=0

    def evaluate(a,b,verify_partition=False):
        nonlocal evaluations
        namespace['SAFETY_COST_CONFIG']=SimpleNamespace(stability_h_meters=15.,stability_a_meters=float(a),stability_b_meters=float(b))
        safe=namespace['compute_map_yaw_bins'](nx,torch.zeros_like(nx),nz,yaw_bins=36).numpy()[:,0]>.5
        evaluations+=1
        if verify_partition:
            ideal=(short<a)&(long<b)
            if not np.array_equal(safe,ideal):
                write(OUT/'partition_disagreement.json',dict(a=a,b=b,locations=np.argwhere(safe!=ideal).tolist()))
                raise AssertionError('Original predicate disagrees with analytic bin boundaries; do not claim an optimal partition')
        key=np.packbits(safe).tobytes()
        if key not in cache:
            sdf=cyclic_sdf(safe)
            accepted=(1-weight)*sdf[ii,lo]+weight*sdf[ii,(lo+1)%36]>=.15
            cache[key]=accepted
        accepted=cache[key]
        return dict(a=float(a),b=float(b),FP=int((accepted&~actual).sum()),
            FP_main=int((accepted[:80]&~actual[:80]).sum()),
            FP_repeat=int((accepted[80:]&~actual[80:]).sum()),
            TP=int((accepted&main_positive).sum())),accepted

    cells=[];zero_fp_positive_union=np.zeros(len(rows),dtype=bool)
    for a0,a1 in zip(a_edges[:-1],a_edges[1:]):
        for b0,b1 in zip(b_edges[:-1],b_edges[1:]):
            if a0>=b1:continue
            a=(a0+a1)/2;b=(b0+b1)/2
            if a>b:
                a=a0+(min(a1,b1)-a0)/3
                b=max(b0,a)+(b1-max(b0,a))*2/3
            if not(a0<a<a1 and b0<b<b1 and a<=b):continue
            row,accepted=evaluate(a,b,True)
            row.update(a_interval=[a0,a1],b_interval=[b0,b1])
            cells.append(row)
            if row['FP']==0:zero_fp_positive_union|=accepted&main_positive
    feasible=[r for r in cells if r['FP']==0]
    assert feasible
    optimum=max(r['TP'] for r in feasible)
    optimal=[r for r in feasible if r['TP']==optimum]
    current,current_accept=evaluate(8.,13.2)
    assert current['FP']==0
    blocked=[]
    for i,r in enumerate(rows[:80]):
        if r['passed'] and not zero_fp_positive_union[i]:
            cohort='load64' if i<64 else 'axis16'
            blocked.append(dict(cohort=cohort,trial_id=r['trial_id'],angle_deg=r['angle_deg'],heading_plane_deg=r['heading_plane_deg']))
    current_metrics={name:confusion(current_accept[sl],actual[sl]) for name,sl in
        [('load64',slice(0,64)),('axis16',slice(64,80)),('repeat8',slice(80,88))]}
    frontier=[]
    for fp in sorted({r['FP'] for r in cells}):
        tp=max(r['TP'] for r in cells if r['FP']<=fp)
        if not frontier or tp>frontier[-1]['TP']:frontier.append(dict(FP_budget=fp,TP=tp))
    primary_frontier=[]
    for fp in sorted({r['FP_main'] for r in cells}):
        tp=max(r['TP'] for r in cells if r['FP_main']<=fp)
        if not primary_frontier or tp>primary_frontier[-1]['TP']:
            repeat_fp=min(r['FP_repeat'] for r in cells if r['FP_main']<=fp and r['TP']==tp)
            primary_frontier.append(dict(main80_FP_budget=fp,TP=tp,additional_repeat8_FP=repeat_fp))
    result=dict(evidence_label='known_data_finite_partition_optimization_not_independent_validation',
        objective='maximize main80 TP subject to empirical FP=0 on main80 plus repeat8',
        parameter_domain=dict(h=15.,a_positive=True,a_le_b=True,b_upper=cap),
        numerical_interval_tolerance=tolerance,interval_cells=len(cells),zero_FP_cells=len(feasible),
        unique_label_patterns=len(cache),original_predicate_calls=evaluations,
        optimum_TP=optimum,optimum_FP=0,optimal_cells=len(optimal),
        optimal_a_extent=[min(r['a_interval'][0] for r in optimal),max(r['a_interval'][1] for r in optimal)],
        optimal_b_extent=[min(r['b_interval'][0] for r in optimal),max(r['b_interval'][1] for r in optimal)],
        current_15_8_13p2=current,current_metrics=current_metrics,current_is_empirically_optimal=current['TP']==optimum,
        positive_cases_in_main80=int(main_positive.sum()),
        positive_cases_possible_at_zero_FP=int(zero_fp_positive_union.sum()),
        impossible_to_accept_at_zero_FP=blocked,FP_TP_frontier=frontier,
        main80_frontier_with_repeats_separate=primary_frontier,
        all_known_load_measurements_are_development_now=True,
        limits=['Optimality is within the current finite-bin model, parameter domain and1e-5 critical-interval numerical tolerance.',
            'Exact float boundary lines and smaller slivers are not a formal continuous proof or useful physical precision.',
            'Intervals form a union; min/max extents are not a guarantee for every pair in their bounding rectangle.',
            'Empirical FP=0 is not a guarantee that true out-of-sample FP is zero.'],
        new_simulation_started=False,production_changed=False)
    write(OUT/'result.json',result);write(OUT/'optimal_regions.json',optimal);write(OUT/'all_regions.json',cells)
    lines=['# 将 h/a/b 标定写成约束优化并求解','',
        '本次仅离线计算。所有已看过的载荷测试明确作为开发数据：主集合64+16=80次，另外8次定向复测用于约束误放行，不重复计入TP收益。没有新增仿真、训练或生产改动。','',
        '## 优化问题','',
        r'固定 h=15。原判据只依赖 a/h、b/h，因此同时优化三个比例冗余的量没有意义。令 q_i(a,b) 为原公式与36-bin/0.15距离场裕量最终输出的放行指示，y_i为冻结的实际通过标签。','',
        r'最大化 TP_main = sum_{i in main80} y_i*q_i(a,b)，约束 FP_all = sum_{i in main80+repeat8}(1-y_i)*q_i(a,b)=0，以及 0<a<=b<=13.2417563822。',
        'b上限沿用已推导的纵向物理边界，不能把这个单向上限解释为全朝向安全保证。',
        '这是在现有数据上限制误放行、尽量保留可行工况的约束分类问题；不是最大化矩形面积，也不把TP完全不能减少当作与原参数比较的必要条件。','',
        '## 为什么没有直接使用梯度下降','',
        '原公式先产生二值航向标签，再计算距离场和通过阈值。因此TP/FP关于a、b是分段常数，小幅改变参数通常不改变任何判定，普通梯度几乎处处为零，边界上则不可导。',
        '可以用可微安全裕度与sigmoid构造替代损失做梯度优化，但这改变了优化目标，仍须回到原硬判据验算，且不能凭局部优化宣称全局最优。这里只剩两个变量，按临界区间求解更直接。','',
        '## 求解方法','',
        '对每个已出现的坡面与航向bin，反解参数改变标签的临界值。对正法线(nx,0,nz)，令R=h*tan(slope)、theta=atan2(sin(yaw)/nz,cos(yaw))，临界半距为R*abs(sin(theta))和R*abs(cos(theta))。',
        '这些阈值划分a/b平面。每个区间内部的二值标签、距离场判定与混淆矩阵保持不变。对全部可行区间调用冻结的原判据验证，再在FP=0的区间里取最大TP。',
        f'总计检查{len(cells)}个可行区间、{len(cache)}种标签模式。每个区间代表点都与原代码直接核对，未用简化公式代替实际评分。',
        '合并小于1e-5参数单位的数值窄缝；未对精确浮点边界线作形式证明。因此这是给定分区数值精度内、当前模型和数据上的最优结果，不是对任意连续浮点点位或真实车辆的无条件证明。','',
        '## 结果','',
        f'FP=0的可行区间为{len(feasible)}个，最高TP={optimum}，共有{len(optimal)}个最优子区域。当前15:8:13.2处于最优区域。',
        f'最优区域外包范围：a约{result["optimal_a_extent"][0]:.6f}到{result["optimal_a_extent"][1]:.6f}，b约{result["optimal_b_extent"][0]:.6f}到{result["optimal_b_extent"][1]:.6f}；这些是区域并集的范围，不能自动视为任意组合都等价。','',
        '| 已知数据 | N | TP | TN | FP | FN |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,m in current_metrics.items():
        n=64 if name=='load64' else 16 if name=='axis16' else 8
        lines.append(f'| {name} | {n} | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} |')
    lines += ['',
        '主80次合计TP=30、TN=44、FP=0、FN=6；8次复测另计。当前参数已达该受约束问题的最优值，修改成最优区域内其他小数不会改善这些已知样本的TP/FP。',
        '所有FP=0区间能够放行的正样本并集也仅有30个，因此另外6个正样本在当前参数族与数值分区内都不能无误放行地恢复。最直接的冲突是36度/45度姿态原测通过而两次复测不通过；仅依赖同一坡度与朝向的确定性判据无法区分它们。','',
        '## 若允许更多FP，能换回多少TP','',
        '下表将主80次与8次复测的FP分开，避免将重复测量当成8个不同姿态。它只展示已有数据上的取舍，不作为改变当前FP=0目标的授权。','',
        '| 主80次FP预算 | 最多TP | 对应最少复测FP |',
        '| ---: | ---: | ---: |']
    for r in primary_frontier:lines.append(f'| {r["main80_FP_budget"]} | {r["TP"]} | {r["additional_repeat8_FP"]} |')
    lines += ['',
        '下一步应在最优区域内选择代表候选，用新的坡度/斜向工况区分它们；不能把本轮已用于求解的数据继续称为独立验证。若更丰富的数据仍暴露不可分冲突，需扩充判据输入或模型，而不是期望换一种优化算法凭空区分相同输入。',
        '本轮不启动新实验，不修改生产参数或训练。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
