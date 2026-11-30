"""Audit existing labels and confusion matrices; no fitting or new simulation."""
import csv
import json
import math
from collections import Counter

from simulation.hab_operational_calibration_20261029 import RUN, plane_accept, write


def main():
    out = RUN / 'label_audit'
    out.mkdir(exist_ok=True)
    dev = json.loads((RUN / 'plane_trials.json').read_text())
    second = json.loads((RUN / 'second_plane_validation/plane_trials.json').read_text())
    real = json.loads((RUN / 'validation_result.json').read_text())
    secondary_predictions = json.loads((RUN / 'second_plane_validation/frozen_predictions.json').read_text())['predictions']
    real_predictions = json.loads((RUN / 'validation/frozen_predictions.json').read_text())['predictions']
    parameters = {'original': [15., 8., 15.], 'candidate': [15., 8.5, 10.]}
    domains = {
        'development200': [r for r in dev['trials'] if r['stage'] == 'development'],
        'unseen_plane48': [r for r in second['trials'] if r['stage'] == 'validation'],
        'real_map44': real['observations'],
    }
    previous = json.loads((RUN / 'FINAL_RESULT.json').read_text())['metrics']
    matrices, audit, fp_rows = {}, {}, {}
    for domain, rows in domains.items():
        n = len(rows)
        positives = sum(r['passed'] for r in rows)
        reason_counts = Counter(reason for r in rows for reason in r['failure_reasons'])
        if domain == 'real_map44':
            max_tilt = max(r['maximum_tilt_deg'] for r in rows)
            attitude_reason = 'excessive_body_tilt'
            id_key = 'task_id'
        else:
            max_tilt = max(math.degrees(math.acos(max(-1., min(1., r['min_normal_alignment'])))) for r in rows)
            attitude_reason = 'attitude_instability'
            id_key = 'trial_id'
        audit[domain] = dict(N=n, observed_pass=positives, observed_fail=n-positives,
            failure_reasons=dict(reason_counts), reason_counts_overlap=True,
            attitude_threshold_failures=reason_counts[attitude_reason],
            max_measured_tilt_deg=max_tilt,
            tilt_reference='world up' if domain == 'real_map44' else 'plane normal')
        matrices[domain], fp_rows[domain] = {}, {}
        for label, params in parameters.items():
            if domain == 'development200':
                predictions = {r[id_key]: plane_accept(r, params, dev['flat_references']) for r in rows}
            else:
                frozen = real_predictions if domain == 'real_map44' else secondary_predictions
                predictions = {r[id_key]: r['accepted'] for r in frozen[label]['rows']}
            tp = sum(predictions[r[id_key]] and r['passed'] for r in rows)
            fp = sum(predictions[r[id_key]] and not r['passed'] for r in rows)
            fn = positives-tp
            tn = n-positives-fp
            assert tp+tn+fp+fn == n
            assert tp == previous[domain][label]['accepted_observed_pass']
            assert fp == previous[domain][label]['accepted_observed_fail']
            selected = [r for r in rows if predictions[r[id_key]] and not r['passed']]
            matrices[domain][label] = dict(parameters=params, N=n, TP=tp, TN=tn, FP=fp, FN=fn,
                accuracy=(tp+tn)/n,
                fp_failure_reasons=dict(Counter(reason for r in selected for reason in r['failure_reasons'])))
            fp_rows[domain][label] = selected
    grid = list(csv.DictReader((RUN / 'optimality_audit/coarse_grid.csv').open()))
    for r in grid:
        for k in r:
            r[k] = float(r[k])
    positives = audit['development200']['observed_pass']
    minimum_errors = min(r['accepted_fail']+positives-r['retained_pass'] for r in grid)
    best = [r for r in grid if r['accepted_fail']+positives-r['retained_pass'] == minimum_errors]
    alternative = dict(objective='minimize FP+FN on development only; not a new candidate selection',
        minimum_errors=int(minimum_errors), accuracy=1-minimum_errors/200,
        tied_grid_groups=len(best), examples=best[:3])
    result = dict(evidence_label='retrospective_label_audit_not_new_validation',
        positive_definition='actual pass under the original comprehensive operational thresholds',
        predicted_positive_definition='allowed by the h/a/b yaw-ESDF screen',
        matrices=matrices, label_audit=audit, alternative_development_objective=alternative,
        physical_hab_identification_supported=False,
        reason='No attitude-threshold failures in development or either validation domain. Operational labels cannot identify overturning sensitivity.',
        no_refitting=True, no_new_simulation=True, production_configuration_changed=False)
    write(out / 'results.json', result)
    write(out / 'false_positive_cases.json', fp_rows)
    lines = ['# h/a/b 标签审计与完整混淆矩阵', '',
        '正类：按原综合运行标准实际通过。预测正类：h/a/b 判据放行。TP=放行且通过，TN=拒绝且未通过，FP=放行但未通过，FN=拒绝但通过。', '',
        '| 工况集 | 参数 h:a:b | N | TP | TN | FP | FN | 准确率 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for domain, groups in matrices.items():
        for label, m in groups.items():
            params = ':'.join(f'{v:g}' for v in m['parameters'])
            lines.append(f'| {domain} | {params} | {m["N"]} | {m["TP"]} | {m["TN"]} | {m["FP"]} | {m["FN"]} | {m["accuracy"]:.1%} |')
    lines += ['', '## 标签问题', '',
        '开发集 200 次中，94 次综合通过、106 次综合失败；但姿态失稳失败为 0 次，相对坡面最大倾角仅 8.46 度。轨迹偏差失败 100 次、航向误差 69 次、静置移动 40 次、制动/滑移 40 次，原因存在重叠。',
        '另 48 次新坡面与 44 条地图路线也没有触发各自的姿态阈值。地图姿态阈值与坡面姿态阈值不同，不合并估计物理倾覆率。',
        '因此这些 FP 是针对综合运行结果的误放行，不是倾覆误判数。此前 15:8.5:10 的有限筛查改善仍是原标签下的事实，但不足以作为物理稳定性参数标定成功的依据；该参数不应凭此替换生产 h/a/b。', '',
        '## 换搜索目标是否有帮助', '',
        '若改为只最小化开发集 FP+FN，现有网格最佳准确率为 72%（TP=73、TN=71、FP=35、FN=21），当前候选为 70%。代价是 FP 从 29 增至 35。该结果仅说明取舍，没有重新选择候选，也没有用验证结果调参。', '',
        '## 后续标定应区分的目标', '',
        '真实 h/a/b 从模型质心、实际接触支撑域计算，先统一坐标轴与判定公式；倾覆边界需用接触、支撑/姿态证据单独验证。滑移、跟踪、航向和终点停车分别统计，不再全部作为倾覆判据的负样本。',
        '当前数据缺少姿态失稳负样本，无法估计对倾覆的检出能力。本次仅审计已有数据，未增加仿真、训练或修改生产参数。']
    (out / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(matrices=matrices, label_audit=audit, alternative=alternative), indent=2))


if __name__ == '__main__':
    main()
