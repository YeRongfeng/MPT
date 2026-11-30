"""Predeclared low-speed curvature diagnostics; never a universal safety limit."""
from __future__ import annotations

import numpy as np


def scope():
    return {
        'evidence_label': 'scout_low_speed_curvature_calibration_diagnostic',
        'surface_speed_mps': .1,
        'max_command_v_mps': .15,
        'max_command_omega_radps': .1,
        'identify_command_omegas_radps': [0., .03, -.03, .06, -.06, .1, -.1],
        'identify_sim_s': 6.,
        'track_sim_s': 10.,
        'settle_sim_s': 2.,
        'stop_sim_s': 2.,
        'candidate_curvatures_m_inv': [.5, 1., 1.5, 2., 2.5, 3.],
        'tracking_gains': {'longitudinal': 1., 'lateral': 4., 'heading': 1.},
        'max_cross_track_m': .05,
        'max_position_error_m': .1,
        'max_heading_error_rad': .1,
        'max_steady_speed_error_fraction': .2,
        'max_steady_command_saturation_fraction': .1,
        'max_arc_curvature_error_fraction': .15,
        'max_final_stopped_speed_mps': .03,
        'max_final_stopped_angular_radps': .03,
        'reserve_fraction': .2,
        'selection_rule': 'Largest contiguous candidate passing both arc directions and both S directions; subtract 20%, round down to 0.1; separately validate the frozen candidate.',
        'controller': 'diagnostic_tracking_controller_with_identified_angular_response_NOT_CAP',
        'resources': 'One isolated headless CPU Gazebo; no training, inference, validation dataset or final test.',
        'limitations': 'Flat-plane tracking first; curvature is conditional on speed, surface and controller. No rough-terrain safety claim.',
    }


def fit_response(trials):
    """Measured, sign-specific monotone inverse, not ideal track-width scaling."""
    rows = [r for r in trials if r['valid_reset'] and r['mode'] == 'identify']
    if len(rows) != 7:
        raise ValueError('All seven declared identification trials are required')
    result = {'forward_gain': float(np.median([r['steady_v_forward_mps']/.1 for r in rows])),
              'positive': [], 'negative': []}
    if not .5 < result['forward_gain'] < 1.5:
        raise ValueError('Unexpected translation response; do not fit a steering-only model')
    for sign, name in ((1, 'positive'), (-1, 'negative')):
        selected = sorted((r for r in rows if r['command_omega_radps']*sign > 0),
                          key=lambda r: abs(r['command_omega_radps']))
        actual = np.array([sign*r['steady_omega_normal_radps'] for r in selected])
        if (actual <= 0).any() or (np.diff(actual) <= 0).any():
            raise ValueError('Steering response is not monotone; do not silently invert it')
        result[name] = [[0., 0.]] + [[float(sign*r['steady_omega_normal_radps']),
                                     abs(r['command_omega_radps'])] for r in selected]
    return result


def dynamics_scope():
    result = scope()
    result.update(evidence_label='scout_flat_plant_curvature_envelope_NOT_path_tracking',
                  controller='measured_feedforward_plus_surface_speed_and_yaw_rate_PI',
                  max_command_v_mps=.25,
                  max_steady_omega_error_fraction=.15,
                  pi_gains={'speed_p': .5, 'speed_i': .8, 'omega_p': .2, 'omega_i': .3},
                  steady_window='t>=2; S reversal additionally excludes t=5..7',
                  selection_rule='Largest contiguous candidate passing both arc directions; subtract 20% and round down to 0.1; separately validate both arcs and both S reversals.',
                  limitations='Flat plant envelope only, not global reference following, CAP compatibility, slopes or rough-terrain safety.')
    return result


def forward_bias(command_omega, trials):
    ordered = sorted(trials, key=lambda r: r['command_omega_radps'])
    return float(np.interp(command_omega,
                          [r['command_omega_radps'] for r in ordered],
                          [r['steady_v_forward_mps']-.1 for r in ordered]))


def select_dynamics_candidate(rows, contract):
    # Reuse the same contiguous rule, with two arc directions rather than four
    # reference-tracking tasks. Duplicating observations is NOT used as evidence.
    last = None
    for curvature in contract['candidate_curvatures_m_inv']:
        group = [r for r in rows if r['curvature_m_inv'] == curvature]
        if len(group) != 2 or not all(r['passed'] for r in group):
            break
        last = curvature
    if last is None:
        return {'status': 'no_candidate', 'curvature_m_inv': None}
    return {'status': 'frozen_plant_candidate_requires_fresh_validation',
            'largest_contiguous_tested_m_inv': last,
            'curvature_m_inv': float(np.floor((last*(1-contract['reserve_fraction'])+1e-9)*10)/10),
            'boundary_identified': last != max(contract['candidate_curvatures_m_inv'])}


def angular_command(desired, response):
    table = np.asarray(response['positive' if desired >= 0 else 'negative'])
    command = np.interp(abs(desired), table[:, 0], table[:, 1])
    return float(np.copysign(command, desired)), bool(abs(desired) >= table[-1, 0])


def fit_xy_curvature(xy):
    """Fit the measured XY arc, not omega/body-forward-speed (slip differs)."""
    xy = np.asarray(xy, dtype=float)
    origin = xy.mean(0)
    centered = xy-origin
    design = np.column_stack([2*centered, np.ones(len(xy))])
    solution, _, rank, _ = np.linalg.lstsq(design, (centered**2).sum(1), rcond=None)
    if rank != 3:
        raise ValueError('Measured arc does not identify a circle')
    radius = np.sqrt(solution[2]+solution[:2]@solution[:2])
    distances = np.linalg.norm(centered-solution[:2], axis=1)
    return {'absolute_curvature_m_inv': float(1/radius),
            'radial_rmse_m': float(np.sqrt(np.mean((distances-radius)**2)))}


def reference_xy(s, curvature, mode='arc', length=1.):
    """Exact XY circle or two tangent circular arcs of opposite curvature."""
    k = float(curvature)
    if mode == 'arc' or s <= length/2:
        return np.array([np.sin(k*s)/k, (1-np.cos(k*s))/k]), k*s, k
    half = length/2
    middle, heading, _ = reference_xy(half, k)
    xy, local_heading, _ = reference_xy(s-half, -k)
    c, sn = np.cos(heading), np.sin(heading)
    return middle + np.array([[c, -sn], [sn, c]]) @ xy, heading+local_heading, -k


def select_candidate(rows, contract):
    last = None
    for curvature in contract['candidate_curvatures_m_inv']:
        group = [r for r in rows if r['curvature_m_inv'] == curvature]
        if len(group) != 4 or not all(r['passed'] for r in group):
            break
        last = curvature
    if last is None:
        return {'status': 'no_candidate', 'curvature_m_inv': None}
    reserve = np.floor((last*(1-contract['reserve_fraction'])+1e-9)*10)/10
    return {'status': 'frozen_candidate_requires_independent_validation',
            'largest_contiguous_tested_m_inv': last, 'curvature_m_inv': float(reserve),
            'boundary_identified': last != max(contract['candidate_curvatures_m_inv'])}
