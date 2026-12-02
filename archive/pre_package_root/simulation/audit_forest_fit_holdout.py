"""Frozen-method diagnostic on independently selected forest validation maps.

No training, dataset replacement, solver tuning, or protected final-test access.
"""
import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch

from boundary_constrained_path import BoundaryConstrainedPathRepresentation, _polyline_sample, canonical_parameter_map
from bspline_utils import create_bspline_geometry_matrices
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG
from simulation.curvature_constrained_fit_probe import geometry, probe


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261022
RMSE_LIMIT = .05
MAX_DEVIATION_LIMIT = .15


def audit_controls(controls, path, map_data, cost_map, matrices):
    position, velocity, curvature = geometry(controls, matrices, 1.)
    yaw = np.arctan2(velocity[:, 1], velocity[:, 0])
    margin = _sample_cost_map_at_xy_yaw(
        torch.tensor(position[None], dtype=torch.float32),
        torch.tensor(yaw[None], dtype=torch.float32), cost_map,
        MAP_CONFIG.cost_map_info(), 'cpu')[0].numpy()
    chord = np.linalg.norm(path[-1, :2]-path[0, :2])
    _, length = _polyline_sample(path[:, :2], np.linspace(0, 1, 50))
    reference, _ = _polyline_sample(path[:, :2], canonical_parameter_map(
        np.linspace(0, 1, len(position)), chord/length))
    deviation = np.linalg.norm(position-reference, axis=1)
    finite = bool(np.isfinite(position).all() and np.isfinite(curvature).all()
                  and np.isfinite(margin).all())
    epsilon = SAFETY_COST_CONFIG.hard_constraint_epsilon
    endpoint_yaw = np.arctan2(np.sin(yaw[[0, -1]]-path[[0, -1], 2]),
                              np.cos(yaw[[0, -1]]-path[[0, -1], 2]))
    endpoint_position = np.linalg.norm(position[[0, -1]]-path[[0, -1], :2], axis=1)
    curvature_ok = finite and float(curvature.max()) <= SAFETY_COST_CONFIG.curvature_limit+epsilon
    stability_ok = finite and float(margin.min()) >= SAFETY_COST_CONFIG.d_safe_meters-epsilon
    boundary_ok = finite and bool((np.abs(position) <= MAP_CONFIG.half_extent-MAP_CONFIG.resolution+epsilon).all())
    endpoint_ok = bool(endpoint_position.max() <= 1e-4 and np.abs(endpoint_yaw).max() <= 1e-4)
    speed_min = float(np.linalg.norm(velocity, axis=1).min())
    nondegenerate = finite and speed_min >= SAFETY_COST_CONFIG.curvature_min_segment_meters*199-1e-6
    rmse = float(np.sqrt(np.mean(deviation**2)))
    maximum = float(deviation.max())
    quality_ok = rmse <= RMSE_LIMIT and maximum <= MAX_DEVIATION_LIMIT
    known = np.asarray(map_data['valid_mask'], bool)
    resolution = float(map_data['resolution'])
    bounds = map_data['bounds']
    ix = np.floor((position[:, 0]-bounds[0])/resolution).astype(int)
    iy = np.floor((position[:, 1]-bounds[2])/resolution).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < known.shape[1]) & (iy < known.shape[0])
    valid = np.zeros(len(position), bool)
    valid[inside] = known[iy[inside], ix[inside]]
    map_valid_ok = bool(valid.all())
    hard_ok = bool(curvature_ok and stability_ok and boundary_ok and endpoint_ok
                   and nondegenerate and map_valid_ok)
    return dict(max_curvature=float(curvature.max()), curvature_ok=curvature_ok,
        stability_margin_min_m=float(margin.min()), stability_ok=stability_ok,
        boundary_ok=boundary_ok, endpoint_ok=endpoint_ok,
        endpoint_position_error_m=float(endpoint_position.max()),
        endpoint_yaw_error_rad=float(np.abs(endpoint_yaw).max()),
        minimum_geometric_speed=speed_min, nondegenerate=nondegenerate,
        original_map_valid_ok=map_valid_ok, position_rmse_m=rmse,
        position_max_deviation_m=maximum, quality_ok=quality_ok,
        hard_ok=hard_ok, provisional_training_target_ok=bool(hard_ok and quality_ok))


def summarize(rows):
    summary = dict(count=len(rows), exceptions=sum('error' in r for r in rows))
    keys = ['curvature_ok', 'stability_ok', 'boundary_ok', 'endpoint_ok',
            'nondegenerate', 'original_map_valid_ok', 'quality_ok', 'hard_ok',
            'provisional_training_target_ok']
    for method in ('baseline', 'candidate'):
        values = [r[method] for r in rows if method in r]
        accepted = [v for v in values if v['hard_ok']]
        summary[method] = {key: sum(v[key] for v in values) for key in keys}
        for key in ('position_rmse_m', 'position_max_deviation_m'):
            a = np.asarray([v[key] for v in accepted])
            summary[method][key+'_hard_pass_only'] = (
                dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)),
                     maximum=float(a.max())) if len(a) else None)
    times = [r['probe']['seconds'] for r in rows if 'probe' in r]
    summary['fitting_seconds'] = dict(total=float(sum(times)),
        median=float(np.median(times)), p95=float(np.percentile(times, 95)), maximum=float(max(times)))
    summary['failed_cases'] = [dict(environment=r['environment'], path=r['path'],
        reasons=[key for key in keys if not r.get('candidate', {}).get(key, False)])
        for r in rows if not r.get('candidate', {}).get('provisional_training_target_ok', False)]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    environments = sorted((ROOT/'data/forest/val').glob('env*'))
    selected = sorted(rng.choice(len(environments), 20, replace=False).tolist())
    requests = []
    for index in selected:
        paths = sorted(environments[index].glob('path_*.p'), key=lambda p: int(p.stem.split('_')[-1]))
        for j in sorted(rng.choice(len(paths), 5, replace=False).tolist()):
            requests.append(dict(environment=environments[index].name, path=paths[j].name))
    manifest = dict(evidence_label='validation_frozen_method_fitting_diagnostic_not_final',
        seed=SEED, split='val', maps=20, paths_per_map=5, count=len(requests),
        requests=requests, solver='unchanged joint100 constrained probe',
        curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
        stability_margin_min_m=SAFETY_COST_CONFIG.d_safe_meters,
        provisional_quality=dict(rmse_max_m=RMSE_LIMIT, corresponding_point_max_m=MAX_DEVIATION_LIMIT,
            semantics='engineering_screen_not_physical_safety_requirement'),
        production_modified=False, dataset_modified=False, training_started=False)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    shutil.copy2(Path(__file__), args.output_dir/'audit_source.py')
    shutil.copy2(Path(__file__).with_name('curvature_constrained_fit_probe.py'), args.output_dir/'probe_source.py')
    rep = BoundaryConstrainedPathRepresentation()
    matrices = dict(fit=create_bspline_geometry_matrices(50, 26, 3),
                    audit=create_bspline_geometry_matrices(10001, 26, 3))
    rows = []
    for request in requests:
        env = ROOT/'data/forest/val'/request['environment']
        row = dict(request)
        try:
            with (env/request['path']).open('rb') as f:
                path = np.asarray(pickle.load(f)['path'], np.float32)
            with (env/'map.p').open('rb') as f:
                map_data = pickle.load(f)
            with np.load(env/'stability_map.npz') as cache:
                cost_map = torch.from_numpy(cache['cost_map'])
            details = {}
            row['probe'] = probe(path, env, rep, matrices, SAFETY_COST_CONFIG.curvature_limit,
                                 visualization=details)
            for method in ('baseline', 'candidate'):
                row[method] = audit_controls(details[method+'_controls'], path,
                                             map_data, cost_map, matrices['audit'])
            # Preserve audited controls, not replacement labels in the dataset.
            np.savez_compressed(args.output_dir/f'{env.name}_{Path(request["path"]).stem}.npz',
                baseline_controls=details['baseline_controls'],
                candidate_controls=details['candidate_controls'], path=path,
                admitted=np.asarray(row['candidate']['provisional_training_target_ok']))
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        rows.append(row)
        with (args.output_dir/'cases.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        print(json.dumps(dict(index=len(rows), **request,
            old_curvature=row.get('baseline', {}).get('max_curvature'),
            new_curvature=row.get('candidate', {}).get('max_curvature'),
            hard_ok=row.get('candidate', {}).get('hard_ok', False),
            quality_ok=row.get('candidate', {}).get('quality_ok', False),
            error=row.get('error')), ensure_ascii=False), flush=True)
    summary = summarize(rows)
    (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = ['# 独立地图固定方法诊断', '',
        '20 张 forest 验证地图，每张预先抽定5条；100条均计入分母。方法未调参，未读取 final。', '',
        '对应点 RMSE≤5cm、最大偏差≤15cm是暂定质量筛选，不是物理安全阈值。', '',
        '| 地图 | 条数 | 旧曲率通过 | 新曲率通过 | 新联合硬检查通过 | 加贴合质量筛选通过 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for env in sorted({r['environment'] for r in rows}):
        subset = [r for r in rows if r['environment'] == env]
        s = summarize(subset)
        lines.append(f'| {env} | {len(subset)} | {s["baseline"]["curvature_ok"]} | '
            f'{s["candidate"]["curvature_ok"]} | {s["candidate"]["hard_ok"]} | '
            f'{s["candidate"]["provisional_training_target_ok"]} |')
    lines += ['', '完整统计见 summary.json；所有失败保留在 cases.jsonl。', '',
        '联合硬检查：10001点解析曲率、旧yaw-ESDF≥0.15m、地图边界、原始valid_mask、'
        '端点位置/朝向≤1e-4及几何导数退化检查。非连续区间数学证明，非3D碰撞/仿真认证。', '',
        '未生成UAV随机mask、未做GPU训练；现有legacy加载器仍会重新拟合，'
        '诊断候选不能直接视为已接入训练。控制点仅保存在此诊断目录。']
    (args.output_dir/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
