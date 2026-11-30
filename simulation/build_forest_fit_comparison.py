"""Build an offline, train-only trajectory comparison; does not change labels."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from boundary_constrained_path import BoundaryConstrainedPathRepresentation
from bspline_utils import create_bspline_geometry_matrices
from map_config import SAFETY_COST_CONFIG
from simulation.curvature_constrained_fit_probe import geometry, probe


ROOT = Path(__file__).resolve().parents[1]
CASES = [
    (0, '明显过冲 / 修正幅度较大'),
    (7, '典型小修正'),
    (1, '同时约束曲率与旧稳定性场'),
    (3, '原拟合已满足曲率 / 不优化'),
    (86, '曲率已通过，但原拟合偏差较大'),
    (94, '求解失败 / 必须拒收'),
]


def arclength(xy):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return distance / distance[-1]


def curve(controls, matrices):
    xy, velocity, curvature = geometry(controls, matrices, 1.)
    # Preserve peak samples as well as a uniform subset for compact HTML.
    peaks = np.flatnonzero((curvature[1:-1] >= curvature[:-2]) &
                           (curvature[1:-1] >= curvature[2:])) + 1
    indices = np.unique(np.r_[np.arange(0, len(xy), 10), peaks, curvature.argmax(), len(xy)-1])
    return dict(xy=np.round(xy[indices], 7).tolist(),
                s=np.round(arclength(xy)[indices], 7).tolist(),
                k=np.round(curvature[indices], 7).tolist(),
                max_k=float(curvature.max()), peak_xy=xy[curvature.argmax()].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rep = BoundaryConstrainedPathRepresentation()
    matrices = dict(fit=create_bspline_geometry_matrices(50, 26, 3),
                    audit=create_bspline_geometry_matrices(10001, 26, 3))
    previous = {r['environment']: r for r in map(json.loads, (
        ROOT/'simulation/diagnostics/forest_constrained_fit_20261022/joint100/cases.jsonl'
    ).read_text().splitlines())}
    cases = []
    for number, title in CASES:
        env = ROOT/'data/forest/train'/f'env{number:06d}'
        with (env/'path_0.p').open('rb') as stream:
            path = np.asarray(pickle.load(stream)['path'], dtype=np.float32)
        captured = {}
        metrics = probe(path, env, rep, matrices, SAFETY_COST_CONFIG.curvature_limit,
                        visualization=captured)
        old = previous[env.name]
        # Detect accidental changes to the numerical prototype or sample source.
        for key in ('curvature_ok', 'legacy_stability_ok', 'boundary_ok'):
            if metrics[key] != old[key]:
                raise RuntimeError(f'{env.name}: changed diagnostic result: {key}')
        for key in ('candidate_max_curvature_10001', 'position_max_deviation_m'):
            if not np.isclose(metrics[key], old[key], rtol=2e-3, atol=1e-4):
                raise RuntimeError(f'{env.name}: diagnostic drift: {key}')
        a, b = np.diff(path[:, :2], axis=0)[:-1], np.diff(path[:, :2], axis=0)[1:]
        denominator = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)*np.linalg.norm(a+b, axis=1)
        raw_k = 2*np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/np.maximum(denominator, 1e-12)
        with (env/'map.p').open('rb') as stream:
            map_data = pickle.load(stream)
        elevation = np.asarray(map_data['tensor'])[:, :, 0]
        valid = np.asarray(map_data['valid_mask'], dtype=bool) & np.isfinite(elevation)
        levels = np.percentile(elevation[valid], [2, 98])
        normalized = np.clip((elevation-levels[0])/max(levels[1]-levels[0], 1e-9), 0, 1)
        raster = np.where(valid, np.nan_to_num(normalized)*254, 255).astype(np.uint8)
        cases.append(dict(id=env.name, title=title, metrics=metrics,
            accepted=all(metrics[k] for k in ('curvature_ok', 'legacy_stability_ok', 'boundary_ok')),
            raw=dict(xy=path[:, :2].tolist(), s=arclength(path[:, :2])[1:-1].tolist(),
                     k=raw_k.tolist(), max_k=float(raw_k.max())),
            baseline=curve(captured['baseline_controls'], matrices['audit']),
            candidate=curve(captured['candidate_controls'], matrices['audit']),
            endpoints=path[[0, -1]].tolist(), elevation=raster.tolist()))
        print(f'{env.name}: accepted={cases[-1]["accepted"]}, '
              f'curvature={cases[-1]["baseline"]["max_k"]:.5f} -> '
              f'{cases[-1]["candidate"]["max_k"]:.5f}', flush=True)
    data = dict(cases=cases, limit=SAFETY_COST_CONFIG.curvature_limit,
                map_bounds=[-10, 10, -10, 10], dataset='forest/train · 每张地图 path_0',
                summary=dict(total=100, baseline_pass=13, candidate_pass=99))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = (Path(__file__).with_name('forest_fit_comparison.template.html')).read_text()
    output = args.output_dir/'comparison.html'
    output.write_text(template.replace('__COMPARISON_DATA__', payload))
    (args.output_dir/'cases.json').write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    print(output, flush=True)


if __name__ == '__main__':
    main()
