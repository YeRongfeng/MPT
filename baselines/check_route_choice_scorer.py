"""CPU-only scoring preflight on analytic paths. Run as python -m baselines.check_route_choice_scorer --output NEW_DIRECTORY."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from baselines.common import evaluate_xy_path
from baselines.forward_path_metrics import audit_native_samples
from path_meanflow.physics.stability_map import compute_world_map_yaw_bins, generate_sdf_from_yaw_stability
from path_meanflow.config import MAP_CONFIG, SAFETY_COST_CONFIG
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle


def line(step, heading=0., length=2., y=0.):
    s = np.linspace(0., length, int(np.ceil(length / step)) + 1)
    d = np.tile([np.cos(heading), np.sin(heading)], (len(s), 1))
    return s, (s - .5 * length)[:, None] * d + [0., y], d, np.zeros_like(d), np.full(s.shape, heading)


def circle(step, radius, turn):
    s = np.linspace(0., radius * np.pi / 2, int(np.ceil(radius * np.pi / (2 * step))) + 1)
    yaw = turn * s / radius
    xy = radius * np.column_stack([turn * np.sin(yaw), turn * (1. - np.cos(yaw))])
    d = np.column_stack([np.cos(yaw), np.sin(yaw)])
    dd = (turn / radius) * np.column_stack([-np.sin(yaw), np.cos(yaw)])
    return s, xy, d, dd, yaw


def uniform_slope(angle_deg, normal_azimuth_deg, reverse=False):
    a, b = np.radians([angle_deg, normal_azimuth_deg])
    n = np.array([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)])
    if reverse:
        n = -n
    one_bin_row = compute_world_map_yaw_bins(*n, yaw_bins=MAP_CONFIG.yaw_bins)
    occupancy = np.broadcast_to(one_bin_row.numpy(), (*MAP_CONFIG.map_shape, MAP_CONFIG.yaw_bins))
    return generate_sdf_from_yaw_stability(occupancy, voxel_size_xy=MAP_CONFIG.resolution,
                                           yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight)


def cases(step, flat, inclined, masks):
    straight = line(step)
    yield 'flat_straight', straight, flat, masks['open'], {}, {}
    for radius in [.8, .625, .55, 1 / 2.1, .4]:
        for turn, side in [(1, 'left'), (-1, 'right')]:
            yield (f'{side}_radius_{radius:.5f}', circle(step, radius, turn), flat, masks['open'],
                   {}, {'curvature_ok': 1 / radius})

    yield 'goal_position_wrong', straight, flat, masks['open'], {'goal_dx': .4}, {'endpoint_position_ok': False}
    yield 'goal_yaw_wrong', straight, flat, masks['open'], {'goal_dyaw': .65}, {'endpoint_yaw_ok': False}
    s, xy, d, dd, yaw = straight
    fake = yaw.copy()
    fake[-1] = .65
    yield ('forged_goal_heading', (s, xy, d, dd, fake), flat, masks['open'],
           {'goal_dyaw': .65}, {'endpoint_yaw_ok': False, 'forward_alignment_ok': False})
    backwards = yaw.copy()
    backwards[(s > .65) & (s < 1.35)] += np.pi
    yield ('reverse_middle', (s, xy, d, dd, backwards), flat, masks['open'], {},
           {'forward_alignment_ok': False})
    # A real corner has two limiting derivatives at the same position and arc length.
    ls, lx, ld, ldd, ly = line(step, length=1.)
    rs, rx, rd, rdd, ry = line(step, np.pi/2, length=1.)
    rx += lx[-1] - rx[0]
    yield ('unrounded_right_angle', (np.r_[ls, rs + ls[-1]], np.vstack([lx, rx]), np.vstack([ld, rd]),
                                    np.vstack([ldd, rdd]), np.r_[ly, ry]),
           flat, masks['open'], {}, {'curvature_ok': False})
    # x=(u^2,y=0): the two branches have the same body yaw but reverse traversal direction.
    distances = np.linspace(0., 1., int(np.ceil(1. / step))+1)
    u = np.r_[-np.sqrt(distances[:0:-1]), np.sqrt(distances)]
    cusp_xy = np.column_stack([u**2, np.zeros_like(u)])
    cusp_d = np.column_stack([2*u, np.zeros_like(u)])
    cusp_dd = np.tile([2., 0.], (len(u), 1))
    cusp_s = np.r_[1. - distances[:0:-1], 1. + distances]
    cusp_yaw = np.zeros_like(u)
    yield ('cusp_reversal', (cusp_s, cusp_xy, cusp_d, cusp_dd, cusp_yaw), flat, masks['open'],
           {'start_yaw': np.pi}, {'regular_ok': False, 'forward_alignment_ok': False,
                                  'curvature_ok': False, 'endpoint_yaw_ok': False})
    # Moving at -179°, requested +179°, wrapped difference is two degrees.
    yield ('wrapped_endpoint', line(step, np.radians(-179)), flat, masks['open'],
           {'goal_yaw': np.radians(179)}, {})
    for name, heading, terrain, stable in [
        ('slope_axis_unsafe', 0., 'original', False), ('slope_diagonal_safe', 40., 'original', True),
        ('rotated_slope_axis_unsafe', 40., 'rotated', False), ('rotated_slope_diagonal_safe', 80., 'rotated', True),
        ('normal_reversed_diagonal_safe', 40., 'reversed', True),
        ('slope_wrap_negative_unsafe', -179.9, 'original', False),
        ('slope_wrap_positive_unsafe', 179.9, 'original', False)]:
        yield name, line(step, np.radians(heading)), inclined[terrain], masks['open'], {}, {'stability_ok': stable}
    yield 'hard_margin_exact_zero', straight, np.zeros_like(flat), masks['open'], {}, {'stability_ok': False}
    for name, key, ok in [('corridor_after_one_erosion', 'single', True),
                          ('corridor_after_two_erosions', 'double', False)]:
        yield name, line(step, y=-.1), flat, masks[key], {}, {'forbidden_ok': ok}
    yield 'endpoints_free_wall_between', straight, flat, masks['wall'], {}, {'forbidden_ok': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    flat = uniform_slope(0., 0.)
    inclined = {'original': uniform_slope(35., 0.), 'rotated': uniform_slope(35., 40.),
                'reversed': uniform_slope(35., 0., True)}
    free = np.ones(MAP_CONFIG.map_shape, dtype=np.float32)
    narrow = np.zeros_like(free)
    narrow[48:51, :] = 1
    single = erode_mask_for_vehicle(narrow)
    wall = free.copy()
    wall[:, 49:51] = 0.
    masks = {'open': free, 'single': single, 'double': erode_mask_for_vehicle(single),
             'wall': erode_mask_for_vehicle(wall)}
    rows = []
    sampled_scores = {}
    for step in (.05, .025):
        for name, geometry, field, mask, override, changed in cases(step, flat, inclined, masks):
            s, xy, d, dd, yaw = geometry
            start = np.r_[xy[0], np.arctan2(d[0, 1], d[0, 0])]
            goal = np.r_[xy[-1], np.arctan2(d[-1, 1], d[-1, 0])]
            start[2] = override.get('start_yaw', start[2])
            goal[0] += override.get('goal_dx', 0.)
            goal[2] = override.get('goal_yaw', goal[2] + override.get('goal_dyaw', 0.))
            for limit in (1.6, 2.1):
                result = audit_native_samples(xy, d, dd, yaw, s, start, goal, field, mask, limit)
                expected = {k: True for k in result if k.endswith('_ok') and k != 'joint_ok'}
                for key, val in changed.items():
                    expected[key] = val if isinstance(val, bool) else val <= limit + 1e-10
                expected['joint_ok'] = all(expected.values())
                mismatch = [k for k, value in expected.items() if result[k] != value]
                rows.append(dict(case=name, spacing_m=step, limit_m_inv=limit,
                                 expected_failures=' '.join(k for k in expected if not expected[k]),
                                 mismatches=' '.join(mismatch), **result))
            if step == .025 and name in ('right_radius_0.40000', 'left_radius_0.40000',
                                           'goal_position_wrong', 'forged_goal_heading'):
                source = SimpleNamespace(start=start, goal=goal, mask=mask, cost_map=field)
                if 'radius_' in name:
                    # Give the 200-point finite-difference reader a densely sampled
                    # circle to isolate its sign convention from input polygon discretization.
                    turn = 1 if name.startswith('left') else -1
                    _, sampled_xy, _, _, sampled_yaw = circle(0.0005, .4, turn)
                else:
                    sampled_xy, sampled_yaw = xy, yaw
                score = evaluate_xy_path(np.column_stack([sampled_xy, sampled_yaw]), source)
                sampled_scores[name] = {k: score[k] for k in
                    ('strict_valid', 'curvature_ok', 'max_curvature', 'endpoint_position_ok', 'endpoint_yaw_ok',
                     'goal_position_error_m', 'goal_yaw_error', 'goal_tangent_yaw_error')}
    # Validate paired symmetry and endpoint-only assumptions using the actual masks and fields.
    expected_yaw_shift = 4  # 40 degrees with 36 yaw bins.
    symmetry = {
        'rotated_esdf_max_abs_error': float(np.max(np.abs(np.roll(inclined['original'], expected_yaw_shift, axis=-1) - inclined['rotated']))),
        'reversed_normal_esdf_max_abs_error': float(np.max(np.abs(inclined['original']-inclined['reversed']))),
        'wall_both_requested_centers_free': bool(masks['wall'][50, 45] and masks['wall'][50, 55]),
        'once_eroded_center_rows': int(single.sum(axis=1).astype(bool).sum()),
        'twice_eroded_center_rows': int(masks['double'].sum(axis=1).astype(bool).sum()),
    }
    mismatches = [r for r in rows if r['mismatches']]
    passed = (not mismatches and symmetry['rotated_esdf_max_abs_error'] < 1e-5
              and symmetry['reversed_normal_esdf_max_abs_error'] < 1e-5
              and symmetry['wall_both_requested_centers_free']
              and symmetry['once_eroded_center_rows'] == 1 and symmetry['twice_eroded_center_rows'] == 0
              and all(not s['strict_valid'] for s in sampled_scores.values())
              and not sampled_scores['goal_position_wrong']['endpoint_position_ok']
              and not sampled_scores['forged_goal_heading']['endpoint_yaw_ok']
              and all(not sampled_scores[k]['curvature_ok'] for k in ('left_radius_0.40000', 'right_radius_0.40000')))
    summary = dict(passed=passed, n_cases=len({r['case'] for r in rows}), n_rows=len(rows),
                   spacing_m=[.05, .025], curvature_limits=[1.6, 2.1],
                   n_rows_with_mismatch=len(mismatches), symmetry=symmetry,
                   body_tangent_tolerance_rad_for_exact_forward_primitives=1e-5, endpoint_position_tolerance_m=0.20,
                   sampled_comparison_uses_dense_circle_input_m=0.0005,
                   sampled_evaluate_xy_path_at_1p6=sampled_scores,
                   scope='Analytic forward geometric fixtures; no learned planner, simulator or protected data.')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'scorer_checks.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit('Scoring preflight failed')


if __name__ == '__main__':
    main()
