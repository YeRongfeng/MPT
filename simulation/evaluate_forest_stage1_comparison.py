"""Paired 1-NFE validation of the forest Stage-1 checkpoints, including BN fix.

Uses the previously frozen Stage-2 validation tasks and source seed. No new
training, target filtering, generated-path correction, or final-test access.
"""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import posterior_pipeline as pipeline
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG
from simulation.offline_pass_rates import summarize_pass_rates


ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def latency(model, batch, device):
    """Single-path forward+200-point geometry decode, with inputs GPU resident."""
    image = batch['map'][:1].to(device)
    start, goal = pipeline.normalize_poses(batch['start_pose'][:1], batch['goal_pose'][:1],
                                            model.coordinate_scale, device)
    source = torch.randn((1, model.num_edges, 2), device=device,
                         generator=torch.Generator(device=device).manual_seed(20350821))
    def generate():
        state = model.sample_pmf_onestep(image, start, goal, source_noise=source, return_residual=True)
        return model.evaluate_trajectory_state(state, start, goal)
    for _ in range(10):
        generate()
    torch.cuda.synchronize()
    samples = []
    for _ in range(50):
        started = time.perf_counter()
        generate()
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-started)*1000)
    return dict(batch_size=1, nfe=1, warmup=10, repeats=50,
        mean_ms=float(np.mean(samples)), median_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
        includes='model_forward_and_200_point_geometry_decode_synchronized_wall_time',
        excludes='map_loading_mask_generation_H2D_transfer_physical_audits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-checkpoint', type=Path,
                        help='Completed Stage-2 run whose frozen tasks, sources and Stage-1 baseline are replayed')
    parser.add_argument('--checkpoint', action='append', default=[], metavar='NAME=PATH',
                        help='Add a named forest checkpoint, including an endpoint Stage-2 checkpoint')
    parser.add_argument('--context-batch-size', type=int, choices=(1, 2, 4), default=4,
                        help='Evaluation memory budget; fixed sources retain original four-context RNG ordering')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    reference_path = (ROOT/args.reference_checkpoint if args.reference_checkpoint else
                      ROOT/'data/path_meanflow_forest_hab_stage2_20261021/stage2_best.pth')
    metadata = torch.load(reference_path, map_location='cpu', weights_only=False)
    if args.reference_checkpoint:
        old_launch = json.loads((reference_path.parent/'RUN_MANIFEST.json').read_text())
        mask_source = json.loads((reference_path.parent/'stage1_method.json').read_text())['mask_source']
        baseline_model_name = 'stage1'
        paths = dict(stage1=metadata['source_checkpoint'], stage2_best=str(reference_path),
                     stage2_last=str(reference_path.parent/'stage2_last.pth'))
    else:
        old_launch = json.loads((reference_path.parent/'run_manifest.json').read_text())
        mask_source = old_launch['mask_source']
        baseline_model_name = 'old_stage1'
        paths = dict(old_stage1='data/path_meanflow_forest_hab_20261021/stage1_best.pth',
                     constrained_stage1='data/path_meanflow_forest_constrained_20261022/stage1_best.pth',
                     bn_fixed_stage1='data/path_meanflow_forest_bn_fixed_20261026/stage1_best.pth')
    indices = list(metadata['fixed_validation_indices'])
    environments = list(metadata['stage2_environment_split']['validation'])
    expected_snapshot = metadata['direct_cost_baseline_snapshot']
    expected_metrics = metadata['direct_cost_baseline_validation_metrics']
    expected_reference_metrics = metadata['direct_cost_validation_metrics']
    environment_split = metadata['stage2_environment_split']
    source_seed = int(old_launch['seed'])+90_000
    dataset, actual_envs = pipeline.make_partial_dataset(metadata['stage2_validation_data'],
        metadata['stage2_validation_split'], compute_stability_map=True,
        compute_stability_if_missing=False, mask_seed=metadata['mask_seed'],
        p_mask=metadata['p_mask'], mask_mode='stage2_independent',
        mask_source=mask_source, vehicle_radius_meters=metadata['vehicle_radius_meters'],
        environment_names=environments, dynamic_mask_noise=False, expected_environment_count=None)
    assert actual_envs == environments and len(indices) == 100
    assert pipeline.fixed_validation_indices_per_environment(dataset, environments,
        count=100, seed=int(old_launch['seed'])+70_000) == indices
    tasks = [dict(index=i, environment=dataset.env_list[dataset.indexDict[i][0]],
                  path_id=dataset.indexDict[i][1]) for i in indices]
    for entry in args.checkpoint:
        name, path = entry.split('=', 1)
        if not name or name in paths:
            raise ValueError('Additional checkpoints need a distinct nonempty name')
        paths[name] = path
    manifest = dict(evidence_label='paired_frozen_validation_diagnostic_not_final',
        reference_checkpoint=str(reference_path.resolve()),
        environment_split=environment_split,
        protected_final_access=False,
        safety_cost_config=SAFETY_COST_CONFIG.to_dict(),
        dataset_root=metadata['stage2_validation_data'], split=metadata['stage2_validation_split'],
        tasks=tasks, conditions=100, sources_per_context=16, trajectories_per_method=1600,
        source_seed=source_seed, mask_seed=metadata['mask_seed'], p_mask=metadata['p_mask'],
        mask_mode='stage2_independent', mask_source=mask_source, nfe=1,
        context_batch_size=args.context_batch_size, source_rng_context_batch_size=4,
        curvature_audit_points=1001,
        hard_stability_margin_m=SAFETY_COST_CONFIG.hard_stability_margin_meters,
        additional_margin_m=SAFETY_COST_CONFIG.d_safe_meters,
        curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
        reported_curvature_limits=[1.6, 2.1],
        relaxed_threshold_is_reporting_only=True,
        checkpoints=paths, generated_path_correction=False, task_filtering=False,
        precomputed_stability_only=True, new_training_started=False)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    del metadata
    device = torch.device('cuda')
    assert torch.cuda.is_available(), 'GPU evaluation requested; cannot silently use CPU'
    loader = DataLoader(Subset(dataset, indices), batch_size=args.context_batch_size, shuffle=False, num_workers=2,
        multiprocessing_context='spawn', persistent_workers=True, pin_memory=True)
    result, snapshots = {}, {}
    first_batch = None
    original_forward = pipeline._direct_cost_forward
    original_validity = pipeline.trajectory_validity_metrics
    for name, path in paths.items():
        print(f'Evaluating {name}: {path}', flush=True)
        model, _, checkpoint = pipeline.load_model(ROOT/path, device)
        for key in ('stability_h_meters', 'stability_a_meters', 'stability_b_meters', 'curvature_limit'):
            assert checkpoint['safety_cost_config'][key] == getattr(SAFETY_COST_CONFIG, key)
        checkpoint_info = dict(epoch=checkpoint.get('stage2_epoch', checkpoint.get('epoch')),
                               global_update=checkpoint.get('stage2_global_update', checkpoint.get('global_update')),
                               target_semantics=checkpoint['demo_target_semantics'])
        paired_baseline = checkpoint.get('direct_cost_baseline_snapshot')
        baseline_name = 'checkpoint_initial_snapshot' if paired_baseline is not None else None
        initial_path = checkpoint.get('stage1_initial_checkpoint')
        if paired_baseline is None and initial_path:
            for source_name, source_path in paths.items():
                if source_name in snapshots and (ROOT/source_path).resolve() == (ROOT/initial_path).resolve():
                    paired_baseline = snapshots[source_name]
                    baseline_name = source_name
                    break
        checkpoint_info['paired_baseline'] = baseline_name or (baseline_model_name if snapshots else None)
        del checkpoint
        model.eval()
        model.use_gradient_checkpoint = False
        # CUDA randn can advance its generator differently for different call
        # sizes. Preserve the original 25 four-context draws before slicing.
        fixed_generator = torch.Generator(device=device).manual_seed(source_seed)
        fixed_sources = torch.cat([
            torch.randn(min(4, len(indices)-offset)*16, model.num_edges, 2,
                        device=device, generator=fixed_generator)
            for offset in range(0, len(indices), 4)
        ], dim=0)
        source_offset = 0
        collected = dict(found=[], max_curvature=[], margin_min=[], finite_ok=[], endpoint_yaw_ok=[])
        def observe_validity(*vargs, **vkwargs):
            flags = original_validity(*vargs, **vkwargs)
            for key in ('finite_ok', 'endpoint_yaw_ok'):
                collected[key].extend(flags[key].cpu().tolist())
            return flags
        def observe(*fargs, **fkwargs):
            nonlocal first_batch, source_offset
            if first_batch is None:
                first_batch = fargs[1]
            count = int(fargs[1]['map'].shape[0])*int(fkwargs['sources_per_context'])
            fkwargs['source'] = fixed_sources[source_offset:source_offset+count]
            source_offset += count
            output = original_forward(*fargs, **fkwargs)
            position = output['physical_geometry']['position']
            finite = (torch.isfinite(position).flatten(1).all(dim=1) &
                      torch.isfinite(output['state']).flatten(1).all(dim=1))
            length = torch.linalg.vector_norm(position[:, 1:]-position[:, :-1], dim=-1).sum(dim=1)
            margin = _sample_cost_map_at_xy_yaw(position, output['physical_geometry']['yaw'],
                output['cost_map'], MAP_CONFIG.cost_map_info(), device)
            collected['found'].extend((finite & (length > 1e-6)).cpu().tolist())
            collected['max_curvature'].extend(output['curvature_audit'].amax(dim=1).cpu().tolist())
            collected['margin_min'].extend(margin.amin(dim=1).cpu().tolist())
            if len(collected['found']) % 320 == 0:
                print(f'{name}: {len(collected["found"])}/1600 candidates', flush=True)
            return output
        started = time.perf_counter()
        # Plain replacements avoid Mock retaining every batch's GPU tensors.
        with patch('posterior_pipeline._direct_cost_forward', new=observe), \
             patch('posterior_pipeline.trajectory_validity_metrics', new=observe_validity):
            metrics, snapshot = pipeline.evaluate_direct_cost_stage2(model, loader, device,
                sources_per_context=16, seed=source_seed,
                baseline_snapshot=(paired_baseline if paired_baseline is not None else snapshots.get(baseline_model_name)),
                return_snapshot=True, sampling_nfe=1)
        assert len(collected['found']) == 1600 and metrics['conditions'] == 100
        assert source_offset == len(fixed_sources)
        if name == baseline_model_name:
            # A mismatch means tasks/masks/noise/checker drifted: stop the comparison.
            for key, value in expected_snapshot.items():
                assert torch.equal(snapshot[key].cpu(), torch.as_tensor(value).cpu()), key
            for key in ('task_cost', 'strict_valid_rate', 'curvature_ok_rate', 'stability_ok_rate', 'forbidden_ok_rate'):
                assert np.isclose(metrics[key], expected_metrics[key], rtol=2e-5, atol=1e-6), (key, metrics[key], expected_metrics[key])
        if (ROOT/path).resolve() == reference_path.resolve():
            for key in ('task_cost', 'strict_valid_rate', 'curvature_ok_rate', 'stability_ok_rate', 'forbidden_ok_rate'):
                assert np.isclose(metrics[key], expected_reference_metrics[key], rtol=2e-5, atol=1e-6), (key, metrics[key], expected_reference_metrics[key])
        snapshots[name] = snapshot
        margin = np.asarray(collected['margin_min'])
        assert metrics['yaw_ok_rate'] == 1.0, 'Additional joint-margin summary requires all endpoint yaws to pass'
        conservative = margin >= SAFETY_COST_CONFIG.d_safe_meters-SAFETY_COST_CONFIG.hard_constraint_epsilon
        conservative_joint = conservative.copy()
        for key in ('curvature_ok', 'forbidden_region_ok'):
            conservative_joint &= snapshot[key].numpy()
        metrics.update(trajectory_count=1600, found_count=sum(collected['found']),
            found_rate=float(np.mean(collected['found'])),
            stability_margin_0p15_pass_rate=float(conservative.mean()),
            joint_margin_0p15_pass_rate=float(conservative_joint.mean()),
            max_curvature_median=float(np.median(collected['max_curvature'])),
            max_curvature_p95=float(np.percentile(collected['max_curvature'], 95)),
            total_evaluation_seconds=time.perf_counter()-started)
        timing = latency(model, first_batch, device)
        records = []
        for i, task in enumerate(tasks):
            for source_index in range(16):
                j = i*16+source_index
                records.append(dict(**task, source_index=source_index,
                    found=collected['found'][j], max_curvature=collected['max_curvature'][j],
                    stability_margin_min_m=collected['margin_min'][j],
                    finite_ok=collected['finite_ok'][j], endpoint_yaw_ok=collected['endpoint_yaw_ok'][j],
                    **{key: bool(value[j]) for key, value in snapshot.items()}))
        reported = summarize_pass_rates(records, SAFETY_COST_CONFIG.hard_constraint_epsilon)
        for key in ('found_rate', 'forbidden_ok_rate', 'stability_ok_rate', 'yaw_ok_rate'):
            assert np.isclose(reported[key], metrics[key], atol=1e-7), key
        assert np.isclose(reported['joint_ok_rate_1p6'], metrics['strict_valid_rate'], atol=1e-7)
        assert np.isclose(reported['safe_at_1_1p6'], metrics['safe_at_1'], atol=1e-7)
        assert np.isclose(reported['safe_at_k_1p6'], metrics['safe_at_k'], atol=1e-7)
        metrics.update(reported)
        result[name] = dict(checkpoint=checkpoint_info, metrics=metrics, timing=timing)
        (args.output_dir/f'{name}.json').write_text(json.dumps(dict(summary=result[name], records=records), indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(method=name, metrics=metrics, timing=timing)), flush=True)
        del model, fixed_sources
        torch.cuda.empty_cache()
    (args.output_dir/'comparison.json').write_text(json.dumps(dict(manifest=manifest, methods=result), indent=2, allow_nan=False)+'\n')
    labels = {'stage1': 'Path MeanFlow（Stage 1）', 'stage2_best': 'Path MeanFlow（Stage 2 best）',
              'stage2_last': 'Path MeanFlow（Stage 2 last）'}
    names = list(result)
    lines = ['# Forest 固定验证：逐项通过率与双曲率口径', '',
        '证据：paired validation diagnostic，不是final；100个原固定任务×16个配对source。',
        '各模型共享相同任务、mask和随机source；单步，无生成后修正，无新筛选、不删除失败任务。', '',
        '| 指标 | '+' | '.join(labels.get(name, name) for name in names)+' |',
        '| --- | '+' | '.join('---:' for _ in names)+' |']
    for label, key in [('生成率', 'found_rate'), ('禁区通过率', 'forbidden_ok_rate'),
                       ('稳定性通过率', 'stability_ok_rate'), ('端点朝向通过率', 'yaw_ok_rate'),
                       ('曲率≤1.6', 'curvature_ok_rate_1p6'), ('曲率≤2.1', 'curvature_ok_rate_2p1'),
                       ('总通过率 κ≤1.6', 'joint_ok_rate_1p6'), ('总通过率 κ≤2.1', 'joint_ok_rate_2p1'),
                       ('Safe@1 κ≤1.6', 'safe_at_1_1p6'), ('Safe@1 κ≤2.1', 'safe_at_1_2p1'),
                       ('Safe@16 κ≤1.6（诊断）', 'safe_at_k_1p6'), ('Safe@16 κ≤2.1（诊断）', 'safe_at_k_2p1')]:
        row = [label]+[f'{100*result[name]["metrics"][key]:.3f}%' for name in names]
        lines.append('| '+' | '.join(row)+' |')
    for label, key in [('平均task cost', 'task_cost'), ('最大曲率中位数', 'max_curvature_median'),
                       ('最大曲率P95', 'max_curvature_p95')]:
        lines.append('| '+label+' | '+' | '.join(f'{result[name]["metrics"][key]:.5f}' for name in names)+' |')
    for label, key in [('单条前向+解码平均ms', 'mean_ms'), ('单条前向+解码中位ms', 'median_ms'),
                       ('单条前向+解码P95ms', 'p95_ms')]:
        lines.append('| '+label+' | '+' | '.join(f'{result[name]["timing"][key]:.3f}' for name in names)+' |')
    lines += ['', '曲率分别报告≤1.6与≤2.1（容差1e-6），均按原1001点解析审计。2.1仅作宽松诊断，不改变训练cost、模型选择或其他约束。',
        '稳定性主口径为原硬阈值余量>0，'
        '不是生成器/拟合的0.15m裕度。额外0.15m通过率另存comparison.json。',
        '禁区包括地图边界和车辆配置空间mask；联合还包含原端点yaw检查。',
        '生成率仅指返回有限非退化曲线，不等于可行率。三约束及联合的分母均为1600，'
        'Safe@1只用每个任务的第一个固定source；Safe@16是覆盖诊断，不能叫部署成功率。',
        '计时为GPU输入已就绪、batch1、前向+200点几何解码的同步wall time；'
        '不含数据读取、mask生成、H2D传输或物理验收，不能称端到端规划时间。',
        'Stage 1布尔快照与参考Stage 2保存的初始快照逐项精确一致；主要标量亦核对一致。',
        '这是固定验证诊断；同源但裁剪区域分离的地图不作为严格跨源OOD证据。单种子比较不代表统计显著性。',
        'warm-start模型的配对改善/回退指标使用其初始化模型作参照；各项绝对通过率的分母和检查规则保持相同。',
        '旧yaw-ESDF不是完整三维碰撞/仿真安全认证。本评估不执行训练或仿真。']
    (args.output_dir/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(args.output_dir/'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
