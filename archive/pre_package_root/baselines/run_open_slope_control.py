"""Isolate the effect of normal channels on an open, fixed vehicle-center mask."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid

from baselines.check_route_choice_maps import START, GOAL, curve_x, witness
from baselines.check_route_choice_normals import CHECKPOINTS, SEED, training_input
from baselines.forward_path_metrics import audit_native_samples
from baselines.run_flat_mask_control import score_model
from baselines.run_route_choice_pair import ROOT, LIMITS, SPACINGS, capture_prepared_maps, write_csv
from dataLoader_dit import compute_world_map_yaw_bins, generate_sdf_from_yaw_stability
from deployment.maps import TerrainMap
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG

CONTROL = ROOT / 'baselines/evaluation_results/terrain_route_choice/flat_mask_20261124_v1'


def surface(x, y):
    """35 degree east-facing rise at center, continuously joined to the flat surroundings."""
    r = np.abs(x)
    # Primitive of an even axial gradient. Height and gradient reach zero at |x|=2.5.
    a = np.zeros_like(x)
    da = np.zeros_like(x)
    core = r <= .5
    a[core], da[core] = r[core], 1.
    middle = (r > .5) & (r <= 1.5)
    u = r[middle] - .5
    a[middle], da[middle] = .5 + np.sin(np.pi * u) / np.pi, np.cos(np.pi * u)
    outer = (r > 1.5) & (r < 2.5)
    u = r[outer] - 1.5
    a[outer] = .5 - .5 * u - .5 * np.sin(np.pi * u) / np.pi
    da[outer] = -.5 * (1 + np.cos(np.pi * u))
    a *= np.sign(x)
    # Cosine taper across the central strip; the checked y=+/-2 m references stay flat.
    v = np.clip((np.abs(y) - .65) / 1.1, 0, 1)
    b = .5 * (1 + np.cos(np.pi * v))
    db = np.where((v > 0) & (v < 1), -.5 * np.pi / 1.1 * np.sin(np.pi * v) * np.sign(y), 0.)
    slope = np.tan(np.deg2rad(35.))
    return slope * a * b, slope * da * b, slope * a * db


def make_slope(out, flat):
    xx, yy = np.meshgrid(flat.x, flat.y)
    height, dx, dy = surface(xx, yy)
    normals = np.stack((-dx, -dy, np.ones_like(dx)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals.astype('float32')
    bits = compute_world_map_yaw_bins(*np.moveaxis(normals, -1, 0), yaw_bins=MAP_CONFIG.yaw_bins)
    esdf = generate_sdf_from_yaw_stability(bits,
                                           voxel_size_xy=MAP_CONFIG.resolution,
                                           yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight)
    with np.load(CONTROL / 'map_open.npz') as base:
        layers = dict(base)
    layers.update(elevation=height.astype('float32'),
                  normal_x=normals[..., 0],
                  normal_y=normals[..., 1],
                  normal_z=normals[..., 2],
                  yaw_v5_esdf=np.asarray(esdf))
    path = out / 'map_slope.npz'
    np.savez_compressed(path, **layers)
    tile = TerrainMap.from_npz(path)
    for k in ('obstacle_mask', 'vehicle_center_mask', 'observed'):
        assert np.array_equal(flat.layers[k], tile.layers[k])
    assert np.array_equal(tile.crop((0., 0.))[1], flat.layers['vehicle_center_mask'])
    return tile


def reference_checks(flat, slope):
    probes = {}
    for name, tile in [('flat', flat), ('slope', slope)]:
        poses = torch.zeros((1, 2, 2))
        yaws = torch.deg2rad(torch.tensor([[0., 50.]]))
        values = _sample_cost_map_at_xy_yaw(poses, yaws, tile.layers['yaw_v5_esdf'],
                                            MAP_CONFIG.cost_map_info(), 'cpu')[0].numpy()
        probes[name] = dict(yaw0_esdf=float(values[0]), yaw50_esdf=float(values[1]))
    assert probes['flat']['yaw0_esdf'] > 0 and probes['flat']['yaw50_esdf'] > 0
    assert probes['slope']['yaw0_esdf'] < 0 < probes['slope']['yaw50_esdf']
    rows = []
    x = np.linspace(-8., 8., 16001)
    for label, side in [('center', 0), ('upper', 1), ('lower', -1)]:
        _, yaw_grid, k_grid = curve_x(x, side)
        arc_grid = cumulative_trapezoid(1 / np.cos(yaw_grid), x, initial=0.)
        for ds in SPACINGS:
            xy, yaw, k = witness(side, ds)
            d = np.column_stack((np.cos(yaw), np.sin(yaw)))
            dd = k[:, None] * np.column_stack((-np.sin(yaw), np.cos(yaw)))
            for name, tile in [('flat', flat), ('slope', slope)]:
                for limit in LIMITS:
                    r = audit_native_samples(xy,
                                             d,
                                             dd,
                                             yaw,
                                             np.interp(xy[:, 0], x, arc_grid),
                                             START,
                                             GOAL,
                                             tile.layers['yaw_v5_esdf'],
                                             tile.layers['vehicle_center_mask'],
                                             limit,
                                             dense_abs_curvature=k_grid)
                    assert r['forbidden_ok'] and r['curvature_ok'] and r['endpoint_yaw_ok']
                    assert r['joint_ok'] == r['stability_ok'] == (name == 'flat' or side != 0)
                    rows.append(
                        dict(map=name, reference=label, step_m=ds, curvature_limit=limit, **r))
    return probes, rows


def map_input_checks(old, new):
    with np.load(old) as a, np.load(new) as b:
        for key in ('source_noise', 'start_condition', 'goal_condition', 'source_seed', 'path_id'):
            assert np.array_equal(a[key], b[key])
        x, y = a['model_input'], b['model_input']
        assert np.array_equal(x[3], y[3])
        unknown = x[3] < .5
        assert np.array_equal(x[:3, unknown], y[:3, unknown])
        changed = (x[:3] != y[:3]).any(axis=0)
        assert changed.any()
        return dict(changed_known_normal_cells=int(changed.sum()),
                    mask_changed_cells=0,
                    hidden_normal_changes=0,
                    identical_source_noise_and_poses=True,
                    new_forwards=int(b['observed_forward_calls']),
                    max_training_tensor_error=float(b['training_input_max_error']))


def make_plot(out, slope, paths):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    east = slope.layers['yaw_v5_esdf'][:, :, MAP_CONFIG.yaw_bins // 2]
    cat = np.where(slope.layers['vehicle_center_mask'] < .5, 0, np.where(east > 0, 1, 2))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.7), sharex=True, layout='constrained')
    for i, (stage, ax) in enumerate(zip(CHECKPOINTS, axes)):
        ax.imshow(cat,
                  extent=(-10, 10, -10, 10),
                  origin='lower',
                  interpolation='nearest',
                  cmap=ListedColormap(['#687783', '#e6f1e9', '#fac7a5']),
                  vmin=0,
                  vmax=2)
        for side in (1, -1):
            xy, _, _ = witness(side, .05)
            ax.plot(*xy.T, color='#4d575b', ls=':', lw=1.8)
        ax.plot(*paths[stage, 'slope'].T, color='#0569a5', lw=2.8)
        ax.plot(*paths[stage, 'flat'].T, color='#733c64', ls='--', lw=1.2)
        ax.set(xlim=(-9, 9), ylim=(-3.5, 3.5), aspect='equal', ylabel=f'Stage {i+1}  y (m)')
    axes[-1].set_xlabel('x (m)')
    fig.suptitle('Same mask, changed surface normals')
    axes[-1].legend(handles=[
        Line2D([0], [0], c='#0569a5', lw=2.8, label='Slope output'),
        Line2D([0], [0], c='#733c64', ls='--', label='Flat output'),
        Line2D([0], [0], c='#4d575b', ls=':', label='Feasible reference'),
        Patch(color='#fac7a5', label='Unstable at yaw 0')
    ],
                    ncol=4,
                    loc='upper center',
                    bbox_to_anchor=(.5, -.20),
                    frameon=False)
    fig.savefig(out / 'paths.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    (out / 'paths').mkdir()
    torch.set_num_threads(1)
    flat = TerrainMap.from_npz(CONTROL / 'map_open.npz')
    design = dict(
        control=str(CONTROL.relative_to(ROOT)),
        map=
        'Open level map with unchanged known and obstacle cells. Only surface height and normals change.',
        flat_paths='Reuse both saved raw stageX_open.npz outputs.',
        physical_center=
        'z=tan(35deg)*x for |x|<=0.5, |y|<=0.65; smooth height joining level outside |x|>=2.5 or |y|>=1.75.',
        endpoint_start=START,
        endpoint_goal=GOAL,
        heading_probe_deg=[0, 50],
        source_seed=SEED,
        mask_noise='identical on both maps',
        primary=
        'Does the new raw slope output pass all gates after the archived flat output fails the slope S gate only?',
        preconditions=
        'Vehicle mask identical. All three references pass on flat. Slope centerline and both archived paths fail only S. Both bypass references pass. Same central XY passes heading 50 deg and fails heading 0.',
        curvature_limits=LIMITS,
        arc_steps=SPACINGS,
        stage_paths={
            k: str(v.relative_to(ROOT))
            for k, v in CHECKPOINTS.items()
        },
        actual_new_query_count=2,
        device='cpu',
        purpose='single-layout single-source normal-only response diagnostic')
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    slope = make_slope(out, flat)
    probes, refs = reference_checks(flat, slope)
    write_csv(out / 'references.csv', refs)
    rows = []
    curves = {}

    def grade(stage, src, ref, dest, tile):
        band = [-3.2, 3.2]
        scores, curve = score_model(stage, dest, ref, tile, band)
        for row in scores:
            row['path_from'] = src
        curves[stage, src] = curve
        rows.extend(scores)
        return scores

    for stage in CHECKPOINTS:
        ref = CONTROL / 'paths' / f'{stage}_open.npz'
        assert all(r['joint_ok'] for r in grade(stage, 'flat', ref, 'flat', flat))
        assert all(r['failed_gates'] == 'stability_ok'
                   for r in grade(stage, 'flat', ref, 'slope', slope))
    write_csv(out / 'before_inference.csv', rows)
    (out / 'pose_probe.json').write_text(json.dumps(probes, indent=2) + '\n')
    s, g = np.float32(START), np.float32(GOAL)
    with tempfile.TemporaryDirectory() as tmp:
        xy, yaw, _ = witness(1, .025)
        oracle = training_input(Path(tmp),
                                slope.layers,
                                s,
                                g,
                                demonstration=np.column_stack((xy, yaw)))
    sources = capture_prepared_maps(out, s, g, {'slope': slope}, {'slope': oracle})
    input_results = {}
    displacement = {}
    for fn in sources:
        stage = fn.stem.split('_')[0]
        input_results[stage] = map_input_checks(CONTROL / 'paths' / f'{stage}_open.npz', fn)
        grade(stage, 'slope', fn, 'slope', slope)
        grade(stage, 'slope', fn, 'flat', flat)
        delta = np.linalg.norm(curves[stage, 'slope'] - curves[stage, 'flat'], axis=1)
        displacement[stage] = float(np.max(delta))
    assert sum(v['new_forwards'] for v in input_results.values()) == 2
    write_csv(out / 'results.csv', rows)
    summary = dict(input_checks=input_results,
                   pose_probe=probes,
                   peak_displacement_same_spline_parameter_m=displacement,
                   slope_1p6={
                       r['stage']: {
                           k: r[k]
                           for k in ('forbidden_ok', 'stability_ok', 'curvature_ok', 'joint_ok',
                                     'min_stability_esdf', 'max_curvature_m_inv',
                                     'min_forbidden_clearance_m')
                       }
                       for r in rows if r['path_from'] == 'slope' and r['map'] == 'slope'
                       and r['step_m'] == .025 and r['kappa_limit_m_inv'] == 1.6
                   })
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    make_plot(out, slope, curves)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
