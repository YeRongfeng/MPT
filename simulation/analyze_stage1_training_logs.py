"""Compare the two complete constrained-target Stage-1 runs without inference."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parents[1]
RUNS = dict(before=ROOT/'data/path_meanflow_forest_constrained_20261022',
            after=ROOT/'data/path_meanflow_forest_bn_fixed_20261026')
TAGS = dict(train='stage1/loss/train', validation='stage1/loss/validation',
    flow='stage1/loss/train_components/flow', endpoint='stage1/loss/train_components/endpoint',
    val_flow='stage1/loss/validation_components/flow',
    val_endpoint='stage1/loss/validation_components/endpoint',
    gradient='stage1/gradient_norm', lr='stage1/learning_rate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    methods, logs, data, step_summaries, logged_updates = {}, {}, {}, {}, {}
    for name, folder in RUNS.items():
        methods[name] = json.loads((folder/'stage1_method.json').read_text())
        logs[name] = (folder/'training.log').read_text()
        ea = EventAccumulator(str(folder/'tensorboard/stage1'), size_guidance={'scalars': 0})
        ea.Reload()
        values = {key: {e.step: e.value for e in ea.Scalars(tag)} for key, tag in TAGS.items()}
        assert len(values['train']) == 20
        data[name] = [dict(epoch=i+1, **{key: value[i] for key, value in values.items()}) for i in range(20)]
        # Compare the same update ranges, rather than different run tails.
        gradients = ea.Scalars('stage1/optimization/gradient_norm_step')
        step_summaries[name] = {}
        for label, lo, hi in [('epochs1to5', 1, 6250), ('epochs6to15', 6251, 18750),
                              ('epochs16to20', 18751, 25000)]:
            selected = np.asarray([e.value for e in gradients if lo <= e.step <= hi])
            assert len(selected) == hi-lo+1 and np.isfinite(selected).all()
            step_summaries[name][label] = dict(count=len(selected),
                mean=float(selected.mean()), median=float(np.median(selected)),
                p95=float(np.percentile(selected, 95)), maximum=float(selected.max()),
                clip_fraction=float((selected > 1.).mean()))
        matches = re.findall(r'stage1 update=(\d+) loss=([^ ]+) grad=([^ ]+) target_std=([^ ]+) used=(\d+) admission_rejected=(\d+)/(\d+)', logs[name])
        logged_updates[name] = {int(m[0]): m[1:] for m in matches}
        admissions = [json.loads(line.split(': ', 1)[1]) for line in logs[name].splitlines()
                      if line.startswith('stage1 target admission:')]
        assert len(admissions) == 20
        assert all(v['train']['used'] == 9234 and v['train']['rejected'] == 766 and
                   v['validation']['used'] == 924 and v['validation']['rejected'] == 76
                   for v in admissions)
    config_keys = ('safety_cost_config', 'model_args', 'representation_semantic_version',
        'environment_split', 'objective_config', 'mask_seed', 'mask_seed_schedule',
        'p_mask', 'mask_noise_std', 'vehicle_radius_meters', 'mask_source',
        'mask_generation_semantics', 'input_mask_semantics', 'canonicalization_semantics',
        'canonical_output_bounds', 'canonical_output_shape', 'canonical_resolution',
        'canonical_sample_policy', 'mask_composition_semantics', 'stability_query_frame',
        'uav_survey_semantics', 'demo_target_semantics', 'data_protocol', 'training_data_contract')
    config_differences = [key for key in config_keys if methods['before'][key] != methods['after'][key]]
    assert not config_differences
    target_files = list((RUNS['before']/'target_cache').glob('*/env*/path_*.npz'))
    assert len(target_files) == 11000
    different_targets = []
    for file in target_files:
        other = RUNS['after']/'target_cache'/file.relative_to(RUNS['before']/'target_cache')
        if file.read_bytes() != other.read_bytes():
            different_targets.append(str(file))
    assert not different_targets
    common = sorted(logged_updates['before'].keys() & logged_updates['after'].keys())
    trace_differences = [i for i in common
        if logged_updates['before'][i][2:] != logged_updates['after'][i][2:]]
    assert len(common) == 251 and not trace_differences
    phases = {}
    for name, rows in data.items():
        phases[name] = {}
        for lo, hi in [(1, 10), (10, 15), (15, 20)]:
            phases[name][f'epoch{lo}to{hi}'] = {
                key: dict(start=rows[lo-1][key], end=rows[hi-1][key],
                          relative_decrease=1-rows[hi-1][key]/rows[lo-1][key])
                for key in ('train', 'flow', 'endpoint')}
    payload = dict(evidence_label='read_only_full_stage1_log_comparison_not_causal_attribution',
        optimizer_updates=0, runs={k: str(v) for k, v in RUNS.items()},
        configurations_identical_keys=list(config_keys), target_cache_files_byte_equal=len(target_files),
        printed_update_traces_matching=len(common), epochs=data,
        gradient_statistics=step_summaries, phases=phases)
    (args.output_dir/'comparison.json').write_text(json.dumps(payload, indent=2)+'\n')
    with (args.output_dir/'epochs.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['run', *data['before'][0]])
        writer.writeheader()
        writer.writerows(dict(run=name, **row) for name, rows in data.items() for row in rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False, 'font.size': 11})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    for ax, key, title in zip(axes.flat, ['train', 'flow', 'endpoint', 'validation'],
        ['训练总loss', '训练MeanFlow项', '训练端点MSE（未乘0.25）', '验证总loss（每轮随机源不同）']):
        ax.axvspan(15, 20, color='#dedede', alpha=.3)
        for name, color, label in [('before', '#bd7431', '上一版：10月22日'),
                                   ('after', '#1762a4', '本轮：10月26日，BN修复')]:
            rows = data[name]
            ax.plot([r['epoch'] for r in rows], [r[key] for r in rows], '-o',
                    color=color, lw=1.8, ms=3, label=label)
        ax.set(title=title, xlabel='轮次', ylabel='loss', xlim=(1, 20))
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle('两次完整Stage 1：差距主要在第16—20轮拉开', fontsize=16)
    fig.savefig(args.output_dir/'loss_comparison.png', dpi=180)
    print(json.dumps(dict(config_differences=config_differences, target_cache_files_equal=len(target_files),
        printed_traces_equal=len(common), phases=phases, gradients=step_summaries,
        selected_epochs={k: [rows[i-1] for i in (1, 5, 10, 15, 16, 17, 20)] for k, rows in data.items()}), indent=2), flush=True)


if __name__ == '__main__':
    main()
