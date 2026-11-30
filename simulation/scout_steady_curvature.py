"""Open-loop flat-plane circle measurement, independent of path tracking."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def scope():
    return {
        'evidence_label': 'flat_open_loop_steady_circle_pilot',
        'controller': 'none_constant_cmd_vel_wheel_targets',
        'target_actual_speed_mps': .1,
        'actual_speed_band_mps': [.08, .12],
        'settle_sim_s': 2.,
        'command_sim_s': 25.,
        'steady_begin_s': 5.,
        'stop_sim_s': 2.,
        'minimum_arc_span_rad': .8,
        'minimum_half_arc_span_rad': .35,
        'maximum_radial_rmse_m': .01,
        'maximum_half_curvature_relative_difference': .15,
        'maximum_half_speed_relative_difference': .15,
        'maximum_abs_roll_pitch_rad': float(np.deg2rad(10)),
        'max_final_stopped_speed_mps': .03,
        'max_final_stopped_angular_radps': .03,
        'reserve_fraction': .2,
        'selection_rule': 'Use stable circles in the actual-speed band. Minimum of the maximum demonstrated curvature in each direction, less 20%, rounded down to 0.1. This is a demonstrated operating candidate, not a mechanical maximum.',
        'resources': 'One isolated CPU headless Gazebo; no CAP, path controller, PI, training or protected evaluation.',
        'surface': 'horizontal plane mu=mu2=1; original Scout model and drive mapping unchanged',
    }


def initial_plan():
    return {'scope': scope(), 'stage': 'initial_constant_commands',
            'cases': [{'mode': 'steady', 'command_v_mps': .1,
                       'command_omega_radps': direction*omega, 'direction': direction,
                       'input_level': level, 'repeat': 0}
                      for level, omega in enumerate([.04, .08, .12]) for direction in (1, -1)]}


def circle_fit(samples):
    xy = np.array([[s['x'], s['y']] for s in samples])
    times = np.array([s['t'] for s in samples])
    origin = xy.mean(0)
    centered = xy-origin
    design = np.column_stack([2*centered, np.ones(len(xy))])
    estimate, _, rank, _ = np.linalg.lstsq(design, np.sum(centered**2, axis=1), rcond=None)
    if rank != 3:
        raise ValueError('No identifiable circle')
    radius = np.sqrt(estimate[2]+estimate[:2]@estimate[:2])
    # Refine actual radial distances; an algebraic fit alone biases short arcs.
    fitted = least_squares(lambda p: np.linalg.norm(centered-p[:2], axis=1)-p[2],
                           [*estimate[:2], radius], bounds=([-np.inf, -np.inf, 1e-6], np.inf))
    center, radius = fitted.x[:2], fitted.x[2]
    offsets = centered-center
    theta = np.unwrap(np.arctan2(offsets[:, 1], offsets[:, 0]))
    span = float(theta[-1]-theta[0])
    return {'radius_m': float(radius), 'signed_curvature_m_inv': float(np.sign(span)/radius),
            'absolute_curvature_m_inv': float(1/radius), 'arc_span_rad': abs(span),
            'geometric_speed_mps': float(radius*abs(span)/(times[-1]-times[0])),
            'radial_rmse_m': float(np.sqrt(np.mean((np.linalg.norm(offsets, axis=1)-radius)**2))),
            'center_xy_m': (center+origin).tolist()}


def analyze(samples, contract):
    steady = [s for s in samples if s['t'] >= contract['steady_begin_s']]
    middle = (steady[0]['t']+steady[-1]['t'])/2
    full = circle_fit(steady)
    first = circle_fit([s for s in steady if s['t'] <= middle])
    last = circle_fit([s for s in steady if s['t'] > middle])
    k_diff = abs(first['absolute_curvature_m_inv']-last['absolute_curvature_m_inv'])/full['absolute_curvature_m_inv']
    v_diff = abs(first['geometric_speed_mps']-last['geometric_speed_mps'])/full['geometric_speed_mps']
    reasons = []
    if full['arc_span_rad'] < contract['minimum_arc_span_rad'] or min(first['arc_span_rad'], last['arc_span_rad']) < contract['minimum_half_arc_span_rad']:
        reasons.append('insufficient_turn_span')
    if max(f['radial_rmse_m'] for f in (full, first, last)) > contract['maximum_radial_rmse_m']:
        reasons.append('not_a_stable_circle')
    if k_diff > contract['maximum_half_curvature_relative_difference']:
        reasons.append('radius_not_steady')
    if v_diff > contract['maximum_half_speed_relative_difference']:
        reasons.append('speed_not_steady')
    if max(max(abs(s['roll']), abs(s['pitch'])) for s in steady) > contract['maximum_abs_roll_pitch_rad']:
        reasons.append('attitude')
    low, high = contract['actual_speed_band_mps']
    return {'circle': full, 'first_half': first, 'last_half': last,
            'half_curvature_relative_difference': float(k_diff), 'half_speed_relative_difference': float(v_diff),
            'stable_circle': not reasons, 'in_actual_speed_band': low <= full['geometric_speed_mps'] <= high,
            'steady_failure_reasons': reasons}


def rescaled_plan(payload):
    contract = scope()
    cases = []
    for row in payload['trials']:
        if row['steady_circle']['circle'] is None:
            continue
        speed = row['steady_circle']['circle']['geometric_speed_mps']
        factor = float(np.clip(contract['target_actual_speed_mps']/speed, .25, 2.5))
        cases.append({'mode': 'steady', 'direction': row['direction'], 'input_level': row['input_level'],
                      'command_v_mps': row['command_v_mps']*factor,
                      'command_omega_radps': row['command_omega_radps']*factor,
                      'source_geometric_speed_mps': speed, 'amplitude_scale': factor, 'repeat': 0})
    return {'scope': contract, 'stage': 'one_open_loop_speed_rescaling', 'cases': cases,
            'note': 'Commands are constant throughout each trial; rescaling between trials is not a feedback controller. Re-measure both speed and radius.'}


def select(payload):
    rows = [r for r in payload['trials'] if r['passed'] and r['steady_circle']['in_actual_speed_band']]
    selected = []
    for direction in (1, -1):
        valid = [r for r in rows if r['direction'] == direction]
        if not valid:
            return {'status': 'no_bidirectional_steady_candidate', 'curvature_m_inv': None}
        selected.append(max(valid, key=lambda r: r['steady_circle']['circle']['absolute_curvature_m_inv']))
    common = min(r['steady_circle']['circle']['absolute_curvature_m_inv'] for r in selected)
    candidate = float(np.floor((common*(1-payload['scope']['reserve_fraction'])+1e-9)*10)/10)
    return {'status': 'candidate_requires_fresh_repeat_validation', 'curvature_m_inv': candidate,
            'common_demonstrated_curvature_m_inv': common,
            'selected_commands': [{k: r[k] for k in ('direction', 'command_v_mps', 'command_omega_radps', 'input_level')} for r in selected],
            'mechanical_limit_identified': False}
