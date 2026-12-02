"""Offline joint calibration on existing load and motion development records.

No Gazebo, training, production edits, or fresh validation. The former validation
records used here are explicitly consumed as development data.
"""
import json
import math
from collections import Counter
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch

from simulation.hab_operational_calibration_20261029 import ROOT, RUN, plane_accept, write
from simulation.search_hab_physical_axes_20261029 import cyclic_sdf, confusion

OUT = ROOT / 'simulation/diagnostics/hab_motion_optimization_20261030'
LOAD = ROOT / 'simulation/diagnostics/hab_theory_validation_20261030'
EXPANDED = ROOT / 'simulation/diagnostics/hab_expanded_selection_20261030'
CONTROLS = {'original': [15., 8., 15.], 'conservative': [15., 8., 13.2],
            'latest': [15., 8.8, 9.3]}
TOL = 1e-5


def records():
    rows, hold_controls = [], []
    for name, file, stage in [
        ('load64', LOAD/'wrench_validation/trials.json', 'validation'),
        ('axis16', LOAD/'axis_cap_validation/trials.json', 'validation'),
        ('repeat8', LOAD/'wrench_validation/repeats36/trials.json', 'validation'),
        ('oblique_dev32', EXPANDED/'development/trials.json', 'development'),
        ('oblique_previous_validation32', EXPANDED/'validation/trials.json', 'sealed_validation')]:
        payload = json.loads(file.read_text())
        assert payload['complete']
        rows += [dict(r, cohort=name, family='load', reference_yaw=[0.], source=str(file))
                 for r in payload['trials'] if r['stage'] == stage]
    for name, file, stage in [
        ('motion160', RUN/'plane_trials.json', 'development'),
        ('motion36', RUN/'second_plane_validation/plane_trials.json', 'validation'),
        ('motion48', RUN/'physical_axes_search/fresh_validation/plane_trials.json', 'validation')]:
        payload = json.loads(file.read_text())
        assert payload['complete']
        for r in payload['trials']:
            if r['stage'] != stage:
                continue
            row = dict(r, cohort=name, family='motion', source=str(file),
                       reference_yaw=payload['flat_references'][r['mode']]['yaw'])
            (hold_controls if r['mode'] == 'hold' else rows).append(row)
    assert len(rows) == 396 and len(hold_controls) == 68
    return rows, hold_controls


def model(rows):
    """Each full reference heading trace requires a>A_i and b>B_i.

    Reduce the original 36-bin periodic ESDF query, including both interpolation
    bins when necessary, over *all* nominal headings, not the initial heading.
    The original predicate/ESDF implementation is retained for verification.
    """
    angles = sorted({r['angle_deg'] for r in rows})
    lookup = {a: i for i, a in enumerate(angles)}
    nx = torch.tensor(np.sin(np.radians(angles))[:, None], dtype=torch.float32)
    nz = torch.tensor(np.cos(np.radians(angles))[:, None], dtype=torch.float32)
    theta = torch.linspace(-torch.pi, torch.pi, 37)[:-1]
    radius = 15*torch.tan(torch.atan2(nx.abs(), nz.abs()))
    inv = torch.atan2(torch.sin(theta)[None, :]/nz, torch.cos(theta)[None, :])
    aa = (radius*torch.sin(inv).abs()).numpy()
    bb = (radius*torch.cos(inv).abs()).numpy()
    owners, ii, lows, weights = [], [], [], []
    for i, row in enumerate(rows):
        alpha = np.radians(row['angle_deg'])
        phi = np.radians(row['heading_plane_deg']) + np.array(row['reference_yaw'])
        yaw = np.arctan2(np.sin(phi), np.cos(alpha)*np.cos(phi))
        ix = ((yaw+np.pi) % (2*np.pi))*36/(2*np.pi)
        owners.extend([i]*len(ix))
        ii.extend([lookup[row['angle_deg']]]*len(ix))
        lows.extend(np.floor(ix).astype(int) % 36)
        weights.extend(ix-np.floor(ix))
    owners = np.array(owners); ii = np.array(ii); lo = np.array(lows)
    w = np.array(weights); hi = (lo+1) % 36
    delta = 1.4*2*np.pi/36; critical = (1-.15/delta)/2
    need_lo, need_hi = w < 1-critical, w > critical
    a_need = np.zeros(len(rows)); b_need = np.zeros(len(rows))
    np.maximum.at(a_need, owners, np.maximum(np.where(need_lo, aa[ii, lo], 0.),
                                           np.where(need_hi, aa[ii, hi], 0.)))
    np.maximum.at(b_need, owners, np.maximum(np.where(need_lo, bb[ii, lo], 0.),
                                           np.where(need_hi, bb[ii, hi], 0.)))
    namespace = dict(torch=torch, np=np)
    exec((RUN/'frozen_legacy_predicate.py').read_text(), namespace)

    def original(a, b):
        namespace['SAFETY_COST_CONFIG'] = SimpleNamespace(
            stability_h_meters=15., stability_a_meters=float(a), stability_b_meters=float(b))
        flags = namespace['compute_map_yaw_bins'](nx, torch.zeros_like(nx), nz, yaw_bins=36).numpy()[:, 0] > .5
        sdf = cyclic_sdf(flags)
        query_ok = (1-w)*sdf[ii, lo] + w*sdf[ii, hi] >= .15
        accepted = np.ones(len(rows), dtype=bool)
        np.logical_and.at(accepted, owners, query_ok)
        return accepted
    return a_need, b_need, original


def boundaries(values, cap):
    values = sorted([0., cap] + [float(v) for v in values if TOL < v < cap-TOL])
    result = [values[0]]
    for v in values[1:]:
        if v-result[-1] > TOL:
            result.append(v)
    if result[-1] < cap:
        result.append(cap)
    return np.array(result)


def main():
    OUT.mkdir(exist_ok=True)
    rows, holds = records()
    a_need, b_need, original = model(rows)
    labels = np.array([r['cohort'] for r in rows]); actual = np.array([r['passed'] for r in rows])
    cohorts = list(dict.fromkeys(labels)); load_mask = np.array([r['family'] == 'load' for r in rows])
    reward = labels != 'repeat8'  # Repeats restrict FP; do not manufacture TP reward.
    controls = {}
    rng = np.random.default_rng(20261030)
    checks = [(p[1], p[2]) for p in CONTROLS.values()] + [tuple(sorted(x)) for x in rng.uniform(.3, 13.24, (40, 2))]
    for a, b in checks:
        assert np.array_equal(original(a, b), (a > a_need) & (b > b_need)), (a, b)
    # Independently compare the unchanged per-trial scorer for fixed controls.
    for name, params in CONTROLS.items():
        accepted = original(*params[1:])
        direct = []
        for r in rows:
            direct.append(plane_accept(dict(r, mode='reference'), params,
                {'reference': {'yaw': r['reference_yaw']}}))
        assert np.array_equal(accepted, direct), name
        controls[name] = {c: confusion(accepted[labels == c], actual[labels == c]) for c in cohorts}
    latest = controls['latest']
    cap = json.loads((LOAD/'axis_cap_validation/frozen_candidate.json').read_text())['max_edge_h15_exact']
    ae, be = boundaries(a_need, cap), boundaries(b_need, cap)
    bmid = (be[:-1]+be[1:])/2
    cells = []
    for i, (a0, a1) in enumerate(zip(ae[:-1], ae[1:])):
        amid = (a0+a1)/2
        accepted = ((amid > a_need)[None, :] & (bmid[:, None] > b_need[None, :]))
        # A nonempty intersection with a<=b exists iff a_lower<b_upper.
        domain = be[1:] > a0+TOL
        mats = {}
        for c in cohorts:
            mask = labels == c
            mats[c] = {'TP': (accepted[:, mask] & actual[mask]).sum(1),
                       'FP': (accepted[:, mask] & ~actual[mask]).sum(1)}
        physical = domain.copy(); joint = domain.copy()
        physical_zero = domain.copy(); joint_zero = domain.copy()
        for c in cohorts:
            ok = (mats[c]['TP'] >= latest[c]['TP']) & (mats[c]['FP'] <= latest[c]['FP'])
            joint &= ok
            joint_zero &= mats[c]['FP'] == 0
            if c in ['load64', 'axis16', 'repeat8', 'oblique_dev32', 'oblique_previous_validation32']:
                physical &= ok
                physical_zero &= mats[c]['FP'] == 0
        total_tp = (accepted & (actual & reward)[None, :]).sum(1)
        total_fp = (accepted & ~actual[None, :]).sum(1)
        load_tp = (accepted & (actual & reward & load_mask)[None, :]).sum(1)
        load_fp = (accepted & (~actual & load_mask)[None, :]).sum(1)
        for j in np.flatnonzero(domain):
            row = dict(a_interval=[float(a0), float(a1)], b_interval=[float(be[j]), float(be[j+1])],
                physical_feasible=bool(physical[j]), joint_feasible=bool(joint[j]),
                load_zero_FP=bool(physical_zero[j]), joint_zero_FP=bool(joint_zero[j]),
                TP=int(total_tp[j]), FP=int(total_fp[j]), load_TP=int(load_tp[j]), load_FP=int(load_fp[j]))
            cells.append(row)
    assert cells

    def point(cell):
        a0, a1 = cell['a_interval']; b0, b1 = cell['b_interval']
        a = (a0+min(a1, b1))/2
        b = (max(b0, a)+b1)/2
        assert a0 < a < a1 and b0 < b < b1 and a <= b
        return [15., a, b]

    def summarize_region(pool, tp_key, fp_key):
        assert pool
        key = min((c[fp_key], -c[tp_key]) for c in pool)
        best = [c for c in pool if (c[fp_key], -c[tp_key]) == key]
        selected = min(best, key=lambda c: sum((x-y)**2 for x, y in zip(point(c)[1:], CONTROLS['latest'][1:])))
        params = point(selected)
        # Prefer readable tenths only when they realize exactly the same pattern.
        rounded = [15., round(params[1], 1), round(params[2], 1)]
        target = original(*params[1:])
        if 0 < rounded[1] <= rounded[2] <= cap and np.array_equal(original(*rounded[1:]), target):
            params = rounded
        assert np.array_equal(original(*params[1:]), (params[1] > a_need) & (params[2] > b_need))
        pred = original(*params[1:])
        area = 0.
        for c in pool:
            a0, a1 = c['a_interval']; b0, b1 = c['b_interval']
            end = min(a1, b1)
            full_end = min(end, b0)
            if full_end > a0:
                area += (full_end-a0)*(b1-b0)
            start = max(a0, b0)
            if end > start:
                area += b1*(end-start)-(end*end-start*start)/2
        return dict(feasible_cells=len(pool),approximate_parameter_area=area,
            best_FP=key[0],best_TP=-key[1],optimal_cells=len(best),
            representative=params,representative_cell=selected,
            metrics={c: confusion(pred[labels == c], actual[labels == c]) for c in cohorts})

    phys_pool = [c for c in cells if c['physical_feasible']]
    joint_pool = [c for c in cells if c['joint_feasible']]
    physical = summarize_region(phys_pool, 'load_TP', 'load_FP')
    joint = summarize_region(joint_pool, 'TP', 'FP')
    # Verify every claimed jointly feasible cell against the actual hard scorer.
    for c in joint_pool:
        params = point(c); pred = original(*params[1:])
        assert np.array_equal(pred, (params[1] > a_need) & (params[2] > b_need))
        for cohort in cohorts:
            m = confusion(pred[labels == cohort], actual[labels == cohort])
            assert m['TP'] >= latest[cohort]['TP'] and m['FP'] <= latest[cohort]['FP']
    zero_load = [c for c in cells if c['load_zero_FP']]
    zero_joint = [c for c in cells if c['joint_zero_FP']]
    zero = dict(load_only_max_TP=max(c['load_TP'] for c in zero_load),
        joint_max_TP=max(c['TP'] for c in zero_joint),
        latest_TP=sum(m['TP'] for c,m in latest.items() if c != 'repeat8'),
        feasible_cells=len(zero_joint))
    selected_pred = original(*joint['representative'][1:])
    previous_pred = original(*CONTROLS['latest'][1:])
    changed = [dict(cohort=r['cohort'],trial_id=r['trial_id'],angle_deg=r['angle_deg'],
        heading_plane_deg=r['heading_plane_deg'],mode=r.get('mode'),passed=r['passed'],
        previous_accepted=bool(o),joint_accepted=bool(n))
        for r,o,n in zip(rows,previous_pred,selected_pred) if o != n]
    # The68 old stationary cases are unused by the fit, but already inspected
    # historically: report them as replay controls, not fresh validation.
    _, _, hold_score = model(holds)
    hold_actual = np.array([r['passed'] for r in holds])
    hold_metrics = {name:confusion(hold_score(*p[1:]),hold_actual)
        for name,p in {**CONTROLS,'joint':joint['representative']}.items()}
    equivalent = {}
    for r,a,b in zip(rows,a_need,b_need):
        if r['family'] == 'motion':
            equivalent.setdefault((float(a),float(b)),[]).append(r)
    conflicts = []
    for (a,b), group in equivalent.items():
        if any(r['passed'] for r in group) and any(not r['passed'] for r in group):
            conflicts.append(dict(a_need=a,b_need=b,cases=[dict(cohort=r['cohort'],trial_id=r['trial_id'],
                angle_deg=r['angle_deg'],heading_plane_deg=r['heading_plane_deg'],mode=r['mode'],
                passed=r['passed'],failure_reasons=r['failure_reasons']) for r in group]))
    per_cohort = {}
    for cohort in cohorts:
        subset = [r for r in rows if r['cohort'] == cohort]
        per_cohort[cohort] = dict(N=len(subset),actual_pass=sum(r['passed'] for r in subset),
            mode_counts=dict(Counter(r.get('mode', 'equivalent_load') for r in subset)),
            failure_reasons=dict(Counter(reason for r in subset for reason in r['failure_reasons'])),
            unique_geometries=len({(r['angle_deg'],r['heading_plane_deg']) for r in subset}))
    write(OUT/'consumed_development_records.json', [dict(source=r['source'],trial_id=r['trial_id'],
        cohort=r['cohort'],angle_deg=r['angle_deg'],heading_plane_deg=r['heading_plane_deg'],
        mode=r.get('mode'),passed=r['passed'],failure_reasons=r['failure_reasons']) for r in rows])
    write(OUT/'feasible_regions.json',joint_pool)
    result = dict(created_local=datetime.now().astimezone().isoformat(),
        evidence_label='existing_data_joint_calibration_development_only_no_fresh_validation',
        problem='Fix h15;0<a<=b<=physical cap. Each cohort TP>=latest and FP<=latest;minimize summed FP then maximize summed TP,repeat8 no TP reward.',
        domain=dict(h=15.,max_b=cap),numerical_interval_tolerance=TOL,
        no_new_simulation=True,no_training=True,production_changed=False,
        former_validation_explicitly_consumed_as_development=True,
        prospective_confirmation_not_read=True,
        records=len(rows),motion_records=int((~load_mask).sum()),load_records=int(load_mask.sum()),
        hold_controls_not_fit=len(holds),cohorts=per_cohort,controls=controls,
        physical_constraints_only=physical,joint_constraints=joint,
        changed_predictions_vs_latest=changed,stationary68_not_fit_replay=hold_metrics,
        conflicting_motion_input_groups=conflicts,
        area_remaining_fraction=joint['approximate_parameter_area']/physical['approximate_parameter_area'],
        strict_improvement_over_latest=any(joint['metrics'][c]['TP']>latest[c]['TP'] or
            joint['metrics'][c]['FP']<latest[c]['FP'] for c in cohorts),
        zero_FP_diagnostic=zero,partition_cells=len(cells),verified_joint_cells=len(joint_pool),
        limits=['All observed data used here are development; no independent improvement claim.',
            'Motion failure combines slip,tracking,heading,braking;not exclusively overturning.',
            'Zero-load-wheel hold differs from moving trials;labels and counts remain separate.',
            'The screen has no speed/curvature/acceleration input;identical plane inputs can have conflicting labels.',
            'Boundaries merge1e-5 slivers;area is within this two-ratio model,not a physical safety region.',
            'Fixed h and nominal reference-heading predictions preserve the existing planner interface.'])
    write(OUT/'result.json',result)
    lines=['# 将运动工况纳入 h/a/b 联合标定','',
        '仅对已有数据离线求解，没有启动新仿真、训练或修改生产参数。所有参与优化的旧验证记录现明确归为开发数据；新准备的确认实验未启动、未读取结果。','',
        '固定h=15，因为原判据仅依赖a/h、b/h；域为0<a<=b<=13.2417563822。保留原36航向bin、0.15m距离场裕量。运动测试沿整个平地参考朝向序列评分，不只使用初始朝向，也不使用实测偏航来修正预测。','',
        '每批分别约束 TP>=最新版15:8.8:9.3且FP<=最新版，再优先减少FP、增加TP。这样不需要任意设定加载/运动的损失权重，也不允许牺牲某批结果换另一批的数字。不能据此声称不存在其他有价值的取舍。',
        f'使用{len(rows)}次记录：152次加载/重复、244次真实运动。三批运动原始数据中的68次静置未混入运动优化。重复8次只约束FP，不创造TP奖励。','',
        f'仅加载约束的可行参数面积：{physical["approximate_parameter_area"]:.6f}；增加运动约束后：{joint["approximate_parameter_area"]:.6f}，剩余比例{result["area_remaining_fraction"]:.2%}。这是a/b参数平面的面积，不是车辆可行地形面积。',
        f'联合问题代表解：{joint["representative"]}。相对最新版是否有各批均不退步的严格改善：{result["strict_improvement_over_latest"]}。','',
        '| 数据 | 方法h:a:b | TP | TN | FP | FN |','|---|---|---:|---:|---:|---:|']
    methods={**{k:(CONTROLS[k],v) for k,v in controls.items()},'joint':(joint['representative'],joint['metrics'])}
    for cohort in cohorts:
        for name,(params, matrices) in methods.items():
            m=matrices[cohort]
            lines.append('| '+cohort+' | '+name+' '+':'.join(f'{x:g}' for x in params)+' | '+' | '.join(str(m[k]) for k in ['TP','TN','FP','FN'])+' |')
    lines += ['',f'若强制所有加载与运动记录FP=0，最多保留TP={zero["joint_max_TP"]}；最新版在这些数据上TP={zero["latest_TP"]}。运动的综合失败标签不能不加区分地当作倾覆硬约束。','',
        f'运动数据没有继续减少满足逐批不退步约束的区域数量（{physical["feasible_cells"]}→{joint["feasible_cells"]}），但最优子区域从{physical["optimal_cells"]}个并列变成{joint["optimal_cells"]}个：运动数据提供了选参依据。',
        '新增恢复的运动正例为32度坡面、朝向67.5/247.5度、0.8m/s直行，各一次。加载记录的判定与最新版一致，未解决已有2次加载FP。',
        f'未参与拟合的68次旧静置回放：最新版{hold_metrics["latest"]}；联合候选{hold_metrics["joint"]}。这些记录历史上已看过，不是独立验证。',
        f'运动数据中有{len(conflicts)}组完全相同的(a_need,b_need)输入却同时存在成功、失败标签，当前静态判据无法将每组中的成功和失败完全分开。例如40度、朝向45度的0.4m/s直行通过，而0.8m/s直行因偏离轨迹/滑移失败。',
        '',
        '## 解释范围','',
        '更多运动约束可以排除不合适参数，但不保证可行域变小后TP、FP都会改善。相同坡度与朝向在不同速度、转向和初始状态下可能有不同结果，而当前静态判据看不到这些量。',
        '所有候选需要新的、预先冻结的运动与加载工况验证。现有数据上的收益只用于提出候选，不能当作已验证的泛化收益。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(records=len(rows),physical=physical,joint=joint,
        area_remaining_fraction=result['area_remaining_fraction'],strict_improvement=result['strict_improvement_over_latest'],
        zero_FP=zero),indent=2))


if __name__ == '__main__':
    main()
