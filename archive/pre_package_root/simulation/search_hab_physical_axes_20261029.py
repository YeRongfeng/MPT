"""Development-only search using body x/y support axes, not min/max-edge axes."""
import json
from dataclasses import replace

import numpy as np

from geometry.scout import SCOUT_GEOMETRY, support_margin
from simulation.hab_operational_calibration_20261029 import RUN, write

OUT = RUN / 'physical_axes_search'


def confusion(accepted, observed):
    return dict(TP=int((accepted & observed).sum()), TN=int((~accepted & ~observed).sum()),
                FP=int((accepted & ~observed).sum()), FN=int((~accepted & observed).sum()))


def queries(rows, references, angle_index):
    ii, lows, weights = [], [], []
    for row in rows:
        alpha = np.radians(row['angle_deg'])
        phi = np.radians(row['heading_plane_deg']) + np.array(references[row['mode']]['yaw'])
        yaw = np.arctan2(np.sin(phi), np.cos(alpha)*np.cos(phi))
        ix = ((yaw+np.pi) % (2*np.pi))*36/(2*np.pi)
        ii.append(angle_index[row['angle_deg']])
        lows.append(np.floor(ix).astype(int) % 36)
        weights.append(ix-np.floor(ix))
    return np.array(ii)[:, None], np.array(lows), np.array(weights)


def cyclic_sdf(safe):
    ix = np.arange(36)
    distance = np.abs(ix[:, None]-ix[None, :])
    distance = np.minimum(distance, 36-distance)*(2*np.pi/36)*1.4
    sdf = []
    for flags in safe:
        if flags.all():
            sdf.append(np.full(36, 50.))
        elif not flags.any():
            sdf.append(np.full(36, -50.))
        else:
            sdf.append(np.min(np.where(~flags[None, :], distance, np.inf), axis=1)
                       -np.min(np.where(flags[None, :], distance, np.inf), axis=1))
    return np.array(sdf)


def main():
    OUT.mkdir(exist_ok=True)
    payload = json.loads((RUN/'plane_trials.json').read_text())
    rows = [r for r in payload['trials'] if r['stage'] == 'development']
    observed = np.array([r['passed'] for r in rows])
    angles = sorted({r['angle_deg'] for r in rows})
    alpha = np.radians(angles)[:, None]
    normals = np.stack([np.sin(alpha), np.zeros_like(alpha), np.cos(alpha)], -1)
    yaw = -np.pi+np.arange(36)*2*np.pi/36
    forward = np.stack(np.broadcast_arrays(np.cos(yaw), np.sin(yaw), -np.tan(alpha)*np.cos(yaw)), -1)
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    left = np.cross(normals, forward)
    g = SCOUT_GEOMETRY
    demand_x = np.abs(g.com_base_xyz_m[0]-g.com_height_flat_ground_m*forward[..., 2]/normals[..., 2])
    demand_y = np.abs(g.com_base_xyz_m[1]-g.com_height_flat_ground_m*left[..., 2]/normals[..., 2])
    ii, low, w = queries(rows, payload['flat_references'], {a:i for i,a in enumerate(angles)})
    cache = {}

    def evaluate(a, b):
        safe = (demand_x < a) & (demand_y < b)
        key = np.packbits(safe).tobytes()
        if key not in cache:
            sdf = cyclic_sdf(safe)
            accepted = ((1-w)*sdf[ii, low]+w*sdf[ii, (low+1) % 36]).min(axis=1) >= .15
            cache[key] = confusion(accepted, observed)
        return dict(a_m=float(a), b_m=float(b), **cache[key])

    # Directly check the optimized expression against the existing body-axis
    # support implementation. A mismatch would invalidate the parameter search.
    for a,b in [(.09,.18),(.2,.11),(.249,.29153)]:
        geometry = replace(g, wheelbase_m=2*a, track_m=2*b)
        direct = support_margin(normals, yaw, geometry) > 0
        assert np.array_equal(direct, (demand_x < a) & (demand_y < b))
    # A millimetre grid is sufficient to expose broad usable regions. Fixed h,
    # true COM offset, independently contracted x/y spans; no yaw-bin/margin,
    # friction, command, pass threshold, or observed labels are changed.
    aa = np.r_[np.arange(.03, .249, .001), .249]
    bb = np.r_[np.arange(.03, .29153, .001), .29153]
    candidates = [evaluate(a,b) for a in aa for b in bb]
    eligible = [r for r in candidates if r['TP'] >= 61]
    key = lambda r: (r['FP'], -r['TP'], (r['a_m']-.249)**2+(r['b_m']-.29153)**2)
    best = min(eligible, key=key)
    ties = [r for r in eligible if (r['FP'], -r['TP']) == (best['FP'], -best['TP'])]
    baseline = json.loads((RUN/'label_audit/results.json').read_text())['matrices']['development200']
    result = dict(evidence_label='development_diagnostic_corrected_axes_not_independent_validation',
        h_m=g.com_height_flat_ground_m, physical_a_m=.249, physical_b_m=.29153,
        candidate=best, original_legacy=baseline['original'], previous_legacy_candidate=baseline['candidate'],
        parameter_grid_groups=len(candidates), unique_label_patterns=len(cache), tied_groups=len(ties),
        tied_ranges=dict(a_m=[min(r['a_m'] for r in ties),max(r['a_m'] for r in ties)],
                         b_m=[min(r['b_m'] for r in ties),max(r['b_m'] for r in ties)]),
        rule='TP >= original61; minimize FP, maximize TP, then choose nearest actual support spans',
        unchanged='original comprehensive labels; same36 yaw bins/1.4yawweight/.15ESDFmargin and measured flat-response query trajectories',
        semantics='effective front/rear x and lateral y half-spans; not physical collision dimensions or legacy min/max edges',
        physical_reference=evaluate(.249,.29153), no_heldout_used_for_selection=True,
        production_configuration_changed=False, new_simulation_started=False)
    write(OUT/'development_result.json', result)
    write(OUT/'coarse_grid.json', candidates)
    write(OUT/'frozen_candidate.json', dict(h_m=result['h_m'], **best, rule=result['rule'],
          frozen_after_development_only=True, no_independent_validation_yet=True))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
