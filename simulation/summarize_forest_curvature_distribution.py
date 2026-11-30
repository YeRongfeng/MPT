"""Summarize existing target/evaluation artifacts; no inference, fitting or training."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from geometry.constrained_training import rejection_reasons


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/path_meanflow_forest_constrained_20261022/target_cache'
EVAL = ROOT / 'simulation/diagnostics/forest_stage1_generation_comparison_20261023_v2'
EDGES = [0., 1.5, 1.600001, 1.7, 1.8, 2., 3., 5., 10., float('inf')]
LABELS = ['<=1.5', '(1.5,1.600001]', '(1.600001,1.7]', '(1.7,1.8]',
          '(1.8,2]', '(2,3]', '(3,5]', '(5,10]', '>10']


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return dict(count=0)
    assert np.isfinite(a).all() and (a >= 0).all()
    return dict(count=len(a),
        quantiles={str(q): float(np.percentile(a, q)) for q in (0, 5, 25, 50, 75, 90, 95, 99, 100)},
        bins=[dict(interval=label, count=int(((a > lo) & (a <= hi)).sum()),
                   fraction=float(((a > lo) & (a <= hi)).mean()))
              for lo, hi, label in zip([-1.] + EDGES[1:-1], EDGES[1:], LABELS)],
        fractions={f'>={x}': float((a >= x).mean()) for x in (1.59, 1.599)},
        pass_fraction=float((a <= 1.600001).mean()),
        fraction_gt_2=float((a > 2).mean()),
        fraction_gt_2_among_failures=float((a > 2).sum()/max((a > 1.600001).sum(), 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    targets, by_task = {}, {}
    for split in ('train', 'val'):
        accepted, production, rejected = [], [], Counter()
        files = sorted((CACHE/split).glob('env*/path_*.npz'))
        for file in files:
            with np.load(file, allow_pickle=False) as saved:
                metrics = json.loads(str(saved['metrics'].item()))
            reasons = rejection_reasons(metrics)
            by_task[split, file.parent.name, int(file.stem.split('_')[-1])] = (metrics, reasons)
            if reasons:
                rejected.update(reasons)
            else:
                accepted.append(metrics['max_curvature'])
                production.append(metrics['production_max_curvature'])
        targets[split] = dict(attempted=len(files), admitted=len(accepted),
            rejected=len(files)-len(accepted), rejection_reasons=dict(rejected),
            dense10001=distribution(accepted), production1001=distribution(production))
    methods, paired, groups = {}, [], {}
    for name in ('old_stage1', 'constrained_stage1'):
        result = json.loads((EVAL/f'{name}.json').read_text())
        records = result['records']
        assert len(records) == 1600
        methods[name] = distribution([r['max_curvature'] for r in records])
        if name == 'constrained_stage1':
            for task in sorted({(r['environment'], r['path_id']) for r in records}):
                metrics, reasons = by_task[('val',) + task]
                candidates = [r['max_curvature'] for r in records
                              if (r['environment'], r['path_id']) == task]
                assert len(candidates) == 16
                paired.append(dict(environment=task[0], path_id=task[1], admitted=not reasons,
                    rejection_reasons=reasons, target_max_curvature=metrics['max_curvature'],
                    prediction_max_curvatures=candidates))
            for label, predicate in (
                ('admitted_target_below_1p599', lambda k: k < 1.599),
                ('admitted_target_at_least_1p599', lambda k: k >= 1.599)):
                selected = [r for r in paired if r['admitted'] and predicate(r['target_max_curvature'])]
                groups[label] = dict(tasks=len(selected), predictions=distribution(
                    [k for row in selected for k in row['prediction_max_curvatures']]))
    old_analysis = json.loads((ROOT/'simulation/diagnostics/forest_overfit_curvature_analysis_20261023/analysis.json').read_text())
    overfit = {}
    for name, arm in old_analysis['arms'].items():
        overfit[name] = distribution([r['max_curvature'] for r in arm['records']])
    payload = dict(evidence_label='posthoc_artifact_only_distribution_diagnostic_not_causal_ablation',
        optimizer_updates=0, new_inference=False, units='m^-1',
        metric='maximum absolute analytic curvature along each trajectory',
        target_cache=str(CACHE), generated_artifacts=str(EVAL),
        target_population=targets, generated=methods, overfit_dense10001=overfit,
        paired_validation_tasks=paired, paired_admitted_groups=groups,
        notes=['Full generated denominator unchanged: 100 fixed validation tasks x16 sources.',
               'Target summaries include only admitted targets. Pair groups are descriptive subsets, not replacement scores.',
               'Sources of a task share conditioning; 1600 candidates are not 1600 independent tasks.',
               'No causal claim from comparison of different target task groups.',
               'Existing generated audits use1001 points; dense target/overfit audits use10001.'])
    (args.output_dir/'distribution.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in payload.items() if k != 'paired_validation_tasks'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
