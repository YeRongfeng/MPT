"""Evaluate existing external planners on the current frozen forest tasks."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from baselines.common import PlanningTask, resample_se2, yaw_and_curvature_from_xy
from geometry.canonicalization import canonicalize_trajectory
from grad_optimizer import trajectory_validity_metrics
from map_config import CANONICAL_MAP_CONFIG, MAP_CONFIG, SAFETY_COST_CONFIG
from simulation.offline_pass_rates import summarize_pass_rates

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'baselines/evaluation_results/forest_current_20261028'
REFERENCE = ROOT / 'simulation/diagnostics/forest_map_stage2_offline_20261028'


class FrozenInputs(torch.utils.data.Dataset):
    def __init__(self, directory, count):
        self.directory, self.count = Path(directory), count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        with np.load(self.directory/f'{index:03d}.npz') as archive:
            return {key: torch.from_numpy(archive[key].copy()) for key in archive.files}


def prepare():
    import posterior_pipeline as pipeline
    OUTPUT.mkdir(exist_ok=False)
    (OUTPUT / 'inputs').mkdir()
    reference = json.loads((REFERENCE / 'manifest.json').read_text())
    checkpoint_path = ROOT / reference.get('reference_checkpoint',
        'data/path_meanflow_forest_map_stage2_20261028/stage2_best.pth')
    checkpoint = torch.load(checkpoint_path,
                            map_location='cpu', weights_only=False)
    assert checkpoint['safety_cost_config'] == SAFETY_COST_CONFIG.to_dict()
    dataset, _ = pipeline.make_partial_dataset(
        reference['dataset_root'], reference['split'], compute_stability_map=True,
        compute_stability_if_missing=False, mask_seed=reference['mask_seed'],
        p_mask=reference['p_mask'], mask_mode='stage2_independent',
        mask_source=reference['mask_source'], vehicle_radius_meters=checkpoint['vehicle_radius_meters'],
        environment_names=checkpoint['stage2_environment_split']['validation'],
        dynamic_mask_noise=False, expected_environment_count=None)
    manifest = dict(evidence_label='paired_current_forest_validation_existing_baseline_checkpoints',
        tasks=reference['tasks'], data_root=reference['dataset_root'], split=reference['split'],
        mask_seed=reference['mask_seed'], mask_mode='stage2_independent',
        p_mask=reference['p_mask'], safety_cost_config=SAFETY_COST_CONFIG.to_dict(),
        baseline_training='existing Neural A* weights; no new training',
        baseline_planner_configuration='existing ROS search and optimization parameters unchanged',
        baseline_mask='current canonical observation sampled at physical grid cell centers; no second erosion',
        baseline_checker='physical stability field and original canonical observation mask',
        baseline_curvature='existing shared 200-point XY finite-difference checker',
        meanflow_curvature='existing 1001-point analytic audit',
        curvature_thresholds=[1.6, 2.1], protected_final_access=False,
        timing='planner compute, excludes map setup and shared hard checker')
    manifest['reference_dir'] = str(REFERENCE.resolve())
    manifest['reference_checkpoint'] = str(checkpoint_path.resolve())
    manifest['environment_split'] = checkpoint['stage2_environment_split']
    manifest['native_planner_curvature_limit'] = 2.1
    manifest['uneven_shard_count'] = 4
    x0, x1, y0, y1 = MAP_CONFIG.bounds
    height, width = MAP_CONFIG.map_shape
    yy, xx = torch.meshgrid(torch.linspace(y0+(y1-y0)/height/2, y1-(y1-y0)/height/2, height),
                            torch.linspace(x0+(x1-x0)/width/2, x1-(x1-x0)/width/2, width), indexing='ij')
    points = torch.stack((xx, yy), -1)
    cx0, cx1, cy0, cy1 = CANONICAL_MAP_CONFIG.bounds
    for n, task in enumerate(manifest['tasks']):
        item = dataset[task['index']]
        assert dataset.env_list[dataset.indexDict[task['index']][0]] == task['environment']
        assert int(item['path_index']) == task['path_id']
        canonical = canonicalize_trajectory(points, item['physical_start_pose'], item['physical_goal_pose'])
        grid = torch.stack((2*(canonical[..., 0]-cx0)/(cx1-cx0)-1,
                            2*(canonical[..., 1]-cy0)/(cy1-cy0)-1), -1)
        world_mask = torch.nn.functional.grid_sample(item['mask'][None, None], grid[None],
            mode='nearest', padding_mode='zeros', align_corners=False)[0, 0]
        fields = {key: item[key].numpy() for key in
            ['map', 'mask', 'start_pose', 'goal_pose', 'physical_start_pose', 'physical_goal_pose',
             'physical_trajectory', 'physical_elevation', 'normals', 'cost_map']}
        fields['world_mask'] = world_mask.numpy()
        np.savez_compressed(OUTPUT / 'inputs' / f'{n:03d}.npz', **fields)
        dataset.env_static_cache.clear()
        if (n+1) % 20 == 0:
            print(f'Frozen {n+1}/100 current forest tasks', flush=True)
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    # Replaying the serialized inputs detects frame, mask or task drift before
    # spending time on ROS searches and per-map construction.
    assert torch.cuda.is_available(), 'GPU required for the frozen-input replay'
    model, _, _ = pipeline.load_model(checkpoint_path, torch.device('cuda'))
    loader = torch.utils.data.DataLoader(FrozenInputs(OUTPUT/'inputs', len(manifest['tasks'])),
                                        batch_size=4, shuffle=False, num_workers=0)
    metrics, snapshot = pipeline.evaluate_direct_cost_stage2(model, loader, torch.device('cuda'),
        sources_per_context=16, seed=reference['source_seed'], return_snapshot=True)
    expected = json.loads((REFERENCE/'stage2_best.json').read_text())
    for key, flags in snapshot.items():
        assert torch.equal(flags.cpu(), torch.tensor([r[key] for r in expected['records']])), key
    for key in ('task_cost', 'strict_valid_rate', 'forbidden_ok_rate', 'stability_ok_rate', 'curvature_ok_rate'):
        assert np.isclose(metrics[key], expected['summary']['metrics'][key], rtol=2e-5, atol=1e-6), key
    (OUTPUT/'input_verification.json').write_text(json.dumps(dict(
        frozen_input_replay_matches_completed_stage2=True, paired_candidate_flags=1600,
        exact_boolean_match_for_all_snapshot_fields=True, metrics=metrics,
        optimizer_updates=0, protected_final_access=False), indent=2)+'\n')
    print('Frozen inputs reproduce all 1600 reference candidate flags and metrics', flush=True)


def load_task(n, metadata):
    with np.load(OUTPUT / 'inputs' / f'{n:03d}.npz') as archive:
        data = {k: archive[k] for k in archive.files}
    task = PlanningTask(environment=metadata['environment'], path_id=metadata['path_id'],
        start=data['physical_start_pose'], goal=data['physical_goal_pose'],
        expert_path=data['physical_trajectory'], elevation=data['physical_elevation'],
        normals=data['normals'].transpose(1, 2, 0), mask=data['world_mask'],
        occupancy=data['world_mask'] < .5, cost_map=data['cost_map'],
        mask_metadata={'source': 'current_frozen_canonical_observation'})
    return task, data


@torch.no_grad()
def score(path, task, data):
    se2 = resample_se2(path, 200)
    _, curvature = yaw_and_curvature_from_xy(se2[:, :2])
    physical = torch.from_numpy(se2[None, :, :2])
    start, goal = torch.from_numpy(task.start), torch.from_numpy(task.goal)
    canonical = canonicalize_trajectory(physical, start, goal)
    flags = trajectory_validity_metrics(physical, torch.from_numpy(task.cost_map), MAP_CONFIG.cost_map_info(),
        analytic_yaw=torch.from_numpy(se2[None, :, 2]),
        analytic_curvature=torch.from_numpy(curvature[None]),
        d_safe=SAFETY_COST_CONFIG.hard_stability_margin_meters,
        mask=torch.from_numpy(data['mask']), mask_trajectory=canonical,
        mask_map_info=CANONICAL_MAP_CONFIG.cost_map_info(),
        start_pose=start[None], goal_pose=goal[None], condition_ids=torch.zeros(1, dtype=torch.long))
    return dict(max_curvature=float(np.abs(curvature).max()),
        finite_ok=bool(np.isfinite(se2).all() and np.isfinite(curvature).all()),
        **{k: bool(torch.as_tensor(flags[k]).item()) for k in
           ['forbidden_region_ok', 'stability_ok', 'endpoint_yaw_ok']})


def run(args):
    manifest = json.loads((OUTPUT / 'manifest.json').read_text())
    suffix = f'.shard_{args.shard_index}_of_{args.shard_count}' if args.shard_count > 1 else ''
    destination = OUTPUT / f'{args.method}{suffix}.json'
    records = []
    if destination.exists():
        records = json.loads(destination.read_text())['records']
    done = {(r['environment'], r['path_id']) for r in records}
    if args.method == 'neural_astar':
        from baselines.neural_astar import plan_neural_astar, load_neural_astar
        load_neural_astar(device='cuda')  # Loading is outside planner timing.
        planner = lambda task: plan_neural_astar(task, device='cuda')
    elif args.method == 't_hybrid':
        from baselines.t_hybrid import plan_t_hybrid
        planner = plan_t_hybrid
    else:
        import baselines.uneven as uneven
        uneven.RUNTIME = OUTPUT / 'uneven_runtime'
        planner = lambda task: uneven.plan_uneven(task, mask_mode='partial',
                    mask_seed=manifest['mask_seed'], p_mask=manifest['p_mask'])
    tasks = list(enumerate(manifest['tasks']))[args.shard_index::args.shard_count]
    if args.limit:
        tasks = tasks[:args.limit]
    for n, metadata in tasks:
        if (metadata['environment'], metadata['path_id']) in done:
            continue
        task, data = load_task(n, metadata)
        if args.method == 'neural_astar':
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = planner(task)
        if args.method == 'neural_astar':
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        row = dict(index=metadata['index'], environment=metadata['environment'],
            path_id=metadata['path_id'], source_index=0, found=bool(result['found']),
            planning_time_s=float(result.get('planner_compute_time_s', elapsed)),
            end_to_end_time_s=elapsed, map_setup_time_s=result.get('map_setup_time_s'),
            failure_reason=result.get('failure_reason'))
        if result['found']:
            row.update(score(result['path'], task, data))
            row['path'] = np.asarray(result['path']).tolist()
        else:
            row.update(max_curvature=None, finite_ok=False, forbidden_region_ok=False,
                       stability_ok=False, endpoint_yaw_ok=False)
            if result.get('diagnostic_tail'):
                row['diagnostic_tail'] = result['diagnostic_tail']
            if result.get('stderr'):
                row['stderr'] = result['stderr']
        records.append(row)
        rates = summarize_pass_rates(records)
        payload = dict(method=args.method, evidence_label=manifest['evidence_label'],
            complete=len(records)==len(tasks), expected_tasks=len(tasks),
            manifest='manifest.json', metrics=rates, records=records)
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
        temporary.replace(destination)
        print(f'{args.method} shard{args.shard_index}: {len(records)}/{len(tasks)} '
              f'found={result["found"]} joint1.6={rates["joint_ok_rate_1p6"]:.1%} '
              f'joint2.1={rates["joint_ok_rate_2p1"]:.1%} elapsed={elapsed:.2f}s', flush=True)


def report():
    manifest = json.loads((OUTPUT / 'manifest.json').read_text())
    assert json.loads((OUTPUT / 'input_verification.json').read_text())['frozen_input_replay_matches_completed_stage2']
    expected = {(t['environment'], t['path_id']) for t in manifest['tasks']}
    methods = {}
    names = {'path_meanflow_stage1': 'Path MeanFlow（Stage 1）',
             'path_meanflow_stage2': 'Path MeanFlow（Stage 2）',
             'neural_astar': 'Neural A*', 't_hybrid': 'T-Hybrid A*',
             'uneven': 'Uneven Planner（部分点云）'}
    stage1_filename = 'stage1.json' if (REFERENCE/'stage1.json').exists() else 'stage1_initial.json'
    for key, filename in [('path_meanflow_stage1', stage1_filename),
                          ('path_meanflow_stage2', 'stage2_best.json')]:
        data = json.loads((REFERENCE / filename).read_text())
        rows = [r for r in data['records'] if r['source_index'] == 0]
        methods[key] = dict(metrics=summarize_pass_rates(rows), records=rows,
                           timing=data['summary']['timing'])
    for method in ['neural_astar', 't_hybrid', 'uneven']:
        sources = [OUTPUT / f'{method}.json'] if method != 'uneven' else [
            OUTPUT / f'uneven.shard_{n}_of_4.json' for n in range(4)]
        rows = []
        for path in sources:
            data = json.loads(path.read_text())
            assert data['complete'] and len(data['records']) == data['expected_tasks'], path
            rows += data['records']
        rows.sort(key=lambda r: r['index'])
        assert len(rows) == 100 and {(r['environment'], r['path_id']) for r in rows} == expected
        # A missing ROS TIMING line used the full call elapsed time in the
        # adapter; keep it out of the pure planner timing, not the quality rate.
        timed = [r for r in rows if method == 'neural_astar' or
                 r['planning_time_s'] != r['end_to_end_time_s']]
        found = [r['planning_time_s'] for r in timed if r['found']]
        budget_tasks = sum(r['failure_reason'] == 'timeout' for r in timed)
        timing = dict(pure_planner_timed_tasks=len(timed)-budget_tasks,
            timeout_budget_tasks=budget_tasks, timed_or_budget_tasks=len(timed), total_tasks=100,
            mean_ms=float(np.mean([r['planning_time_s'] for r in timed])*1000) if timed else None,
            median_ms=float(np.median([r['planning_time_s'] for r in timed])*1000) if timed else None,
            p95_ms=float(np.percentile([r['planning_time_s'] for r in timed], 95)*1000) if timed else None,
            mean_found_ms=float(np.mean(found)*1000) if found else None,
            mean_end_to_end_s=float(np.mean([r['end_to_end_time_s'] for r in rows])),
            mean_map_setup_s=float(np.mean([r['map_setup_time_s'] for r in rows
                if r['map_setup_time_s'] is not None])) if any(r['map_setup_time_s'] is not None for r in rows) else None)
        methods[method] = dict(metrics=summarize_pass_rates(rows), timing=timing,
                               failures={reason: sum(r['failure_reason'] == reason for r in rows)
                                         for reason in sorted({r['failure_reason'] for r in rows if r['failure_reason']})},
                               records=rows)
    for data in methods.values():
        assert len(data['records']) == 100
        assert {(r['environment'], r['path_id']) for r in data['records']} == expected
    output = dict(manifest=manifest, methods=methods)
    (OUTPUT / 'comparison.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    columns = list(methods)
    lines = ['# 当前 forest 固定100任务：外部 baseline 离线比较', '',
        '每种方法每任务一次输出，分母均为100；Path MeanFlow固定使用原source_index=0，不作多次采样筛选。',
        '这是现有权重与现有ROS配置在当前forest上的验证诊断，不是所有方法重新训练/调参后的最终比较。', '',
        '| 指标 | '+' | '.join(names[k] for k in columns)+' |',
        '| --- | '+' | '.join('---:' for _ in columns)+' |']
    for label, key in [('找到路径/生成率','found_rate'),('禁区通过率','forbidden_ok_rate'),
                       ('稳定性通过率','stability_ok_rate'),('端点朝向通过率','yaw_ok_rate'),
                       ('曲率≤1.6','curvature_ok_rate_1p6'),('曲率≤2.1','curvature_ok_rate_2p1'),
                       ('联合/Safe@1，曲率≤1.6','joint_ok_rate_1p6'),
                       ('联合/Safe@1，曲率≤2.1','joint_ok_rate_2p1')]:
        lines.append('| '+label+' | '+' | '.join(f'{100*methods[k]["metrics"][key]:.1f}%' for k in columns)+' |')
    lines += ['', '| 计时 | '+' | '.join(names[k] for k in columns)+' |',
              '| --- | '+' | '.join('---:' for _ in columns)+' |']
    for label, key in [('平均规划耗时 ms','mean_ms'),('规划耗时中位数 ms','median_ms'),
                       ('规划耗时P95 ms','p95_ms'),('找到路径任务平均规划耗时 ms','mean_found_ms')]:
        values=[]
        for k in columns:
            t=methods[k]['timing']; value=t.get(key)
            if key=='mean_found_ms' and k.startswith('path_meanflow'):
                value=t['mean_ms']
            values.append('—' if value is None else f'{value:.2f}')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    lines += ['', '计时不含地图构建和统一物理验收；Uneven Planner包含Kino A*、初值构造与ALM优化。',
        '正常任务采用ROS报告的规划时间；T-Hybrid搜索超时按原60秒预算计入总体规划均值，超时数量另记。其他缺失TIMING的异常任务仅从规划计时中剔除，质量指标仍以100为分母。计时覆盖数与地图构建耗时另见comparison.json。',
        '搜索评估为并发运行，所列为观察到的wall time，不据此给出隔离硬件下的精确加速倍数。Path MeanFlow计时为已完成独立评估的GPU前向+200点解码；Neural A*包含栅格输入转换及路径解码。',
        '任务、起终点、原canonical mask、当前h/a/b及物理stability field相同。原1600条Stage2候选的布尔验收标记已由冻结输入逐项重放一致。',
        '外部栅格规划器使用原canonical观测在物理栅格中心的最近邻采样；评分仍查询原canonical mask，没有再次腐蚀。',
        'Neural A*沿用此前组合数据训练的权重，未在新forest上重训；T-Hybrid和Uneven沿用现有ROS配置，原生转弯上限仍为2.1。≤1.6列是收紧阈值审计，不代表它们已按1.6重新配置后的表现。',
        'Path MeanFlow使用1001点解析曲率审计；外部方法沿用原200点离散XY曲率检查，没有新增平滑或轨迹修复。',
        '旧800任务结果、作废的空地图缓存结果、仿真结果均未混入本表；未访问protected final。',
        '同源但裁剪区域分离的地图不作为严格跨源OOD证据。']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(OUTPUT / 'REPORT.md')


def main():
    global OUTPUT, REFERENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--reference-dir', type=Path, default=REFERENCE)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--method', choices=['neural_astar', 't_hybrid', 'uneven'])
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    OUTPUT, REFERENCE = args.output_dir.resolve(), args.reference_dir.resolve()
    torch.set_num_threads(1)
    if args.prepare:
        prepare()
    elif args.report:
        report()
    else:
        if not args.method:
            parser.error('--method required unless preparing')
        run(args)


if __name__ == '__main__':
    main()
