"""Read-only diagnostics of the fixed paired paths and recorded executions."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, map_coordinates

from geometry.scout import support_margin

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'simulation/ros_ws/runtime/paired_old20_replay_20261029'
OUT = ROOT/'simulation/diagnostics/paired_old20_failure_analysis_20261029'


def main():
    OUT.mkdir(exist_ok=True)
    grid = np.load(RUN/'live_full_grid.npz')
    resolution = float(grid['x'][1]-grid['x'][0])
    target = -10+(np.arange(100)+.5)*.2
    ix = np.abs(grid['x'][:,None]-target).argmin(axis=0)
    iy = np.abs(grid['y'][:,None]-target).argmin(axis=0)
    normal_grid = np.stack([grid[k] for k in ['normal_x','normal_y','normal_z']],axis=-1)
    valid_grid = (np.isfinite(grid['elevation']) & np.isfinite(normal_grid).all(-1)
                  & (np.linalg.norm(normal_grid,axis=-1)>1e-6) & (grid['obstacle_mask']<=.5))
    mask = binary_erosion(valid_grid[np.ix_(iy,ix)],
        structure=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=bool),border_value=1)
    assert abs(float(mask.mean())-.8388)<1e-7
    rows = []
    for version in ['mpt_previous', 'mpt_current']:
        for task_id in range(20):
            name = f'task_{task_id:03d}.json'
            plan = json.loads((RUN/'plans'/version/name).read_text())
            execution = json.loads((RUN/'executions'/version/name).read_text())
            path = np.asarray(plan['path'], dtype=float)
            xy = path[:, :2]
            delta = np.diff(xy, axis=0)
            segment_length = np.linalg.norm(delta, axis=1)
            cumulative = np.r_[0., np.cumsum(segment_length)]
            curvature = np.abs(np.asarray(plan['curvature']))
            dense = np.concatenate([np.linspace(a,b,max(1,int(np.ceil(np.linalg.norm(b-a)/.1)))+1)
                                    for a,b in zip(xy[:-1],xy[1:])])
            cells = np.floor((dense+10)/.2).astype(int)
            inside = ((cells>=0)&(cells<100)).all(axis=1)
            allowed = inside.copy()
            allowed[inside] &= mask[cells[inside,1],cells[inside,0]]
            # Same interior tangent definition as the execution script.
            tangent = np.gradient(xy, axis=0)
            yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
            yaw[0], yaw[-1] = plan['start'][2], plan['goal'][2]
            turn = np.abs(np.diff(np.unwrap(yaw)))
            coords = np.array([(xy[:, 1]-grid['y'][0])/resolution,
                               (xy[:, 0]-grid['x'][0])/resolution])
            normals = np.stack([map_coordinates(grid[k], coords, order=1, mode='constant', cval=np.nan)
                                for k in ['normal_x', 'normal_y', 'normal_z']], axis=-1)
            normalized = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
            slope_deg = np.degrees(np.arccos(np.clip(np.abs(normalized[:, 2]), 0, 1)))
            margin = support_margin(normals, yaw)
            valid = np.isfinite(margin)
            samples = execution['samples']
            actual_xy = np.array([[s['x'], s['y']] for s in samples])
            distances = np.linalg.norm(actual_xy-np.asarray(plan['goal'][:2]), axis=1)
            yaw_error = np.abs(np.arctan2(np.sin(np.array([s['yaw'] for s in samples])-plan['goal'][2]),
                                         np.cos(np.array([s['yaw'] for s in samples])-plan['goal'][2])))
            up_z = np.cos([s['roll'] for s in samples])*np.cos([s['pitch'] for s in samples])
            row = dict(version=version, task_id=task_id, status=execution['status'],
                length_m=float(cumulative[-1]), length_ratio=float(cumulative[-1]/np.linalg.norm(xy[-1]-xy[0])),
                saved_dense200_curvature_max=float(curvature.max()),
                saved_dense200_curvature_p95=float(np.percentile(curvature,95)),
                last_2m_curvature_max=float(curvature[cumulative >= cumulative[-1]-2].max()),
                total_heading_change_rad=float(turn.sum()),
                maximum_slope_deg=float(np.nanmax(slope_deg)),
                support_margin_min_m=float(np.min(margin[valid])) if valid.any() else None,
                support_invalid_points=int((~valid).sum()),
                reference_support_margin_pass=bool(valid.all() and (margin>0).all()),
                reference_support_margin_015_pass=bool(valid.all() and (margin>=.15).all()),
                reference_polyline_mask_pass=bool(allowed.all()),
                ever_entered_goal_position=bool(np.any(distances<=.35)),
                ever_met_position_and_yaw=bool(np.any((distances<=.35)&(yaw_error<=.35))),
                tracking_rmse_m=execution['tracking_rmse_m'],
                body_tilt_over_90deg=bool(np.any(up_z<0)),
                observed_yaw_rate_p95=float(np.percentile(np.abs([s['angular_z'] for s in samples]),95)),
                observed_speed_p95=float(np.percentile(np.abs([s['linear_x'] for s in samples]),95)),
                endpoint_error_m=execution['endpoint_error_m'],
                endpoint_yaw_error_rad=execution['endpoint_yaw_error_rad'])
            rows.append(row)
    summary = {}
    for version in ['mpt_previous','mpt_current']:
        group = [r for r in rows if r['version']==version]
        failures = [r for r in group if r['status']!='succeeded']
        summary[version] = dict(tasks=len(group),
            success=sum(r['status']=='succeeded' for r in group),
            failures_ever_entered_position=sum(r['ever_entered_goal_position'] for r in failures),
            failures_ever_met_position_and_yaw=sum(r['ever_met_position_and_yaw'] for r in failures),
            failed_before_ever_entering_position=sum(not r['ever_entered_goal_position'] for r in failures),
            dense200_curvature_le_1p6=sum(r['saved_dense200_curvature_max']<=1.6+1e-6 for r in group),
            dense200_curvature_le_2p1=sum(r['saved_dense200_curvature_max']<=2.1+1e-6 for r in group),
            reference_support_margin_pass=sum(r['reference_support_margin_pass'] for r in group),
            reference_support_margin_015_pass=sum(r['reference_support_margin_015_pass'] for r in group),
            reference_polyline_mask_pass=sum(r['reference_polyline_mask_pass'] for r in group),
            body_tilt_over_90deg=sum(r['body_tilt_over_90deg'] for r in group),
            medians={key:float(np.median([r[key] for r in group if r[key] is not None]))
                     for key in ['length_m','length_ratio','saved_dense200_curvature_max',
                         'saved_dense200_curvature_p95','last_2m_curvature_max',
                         'total_heading_change_rad','maximum_slope_deg','support_margin_min_m',
                         'observed_yaw_rate_p95','observed_speed_p95']})
    result=dict(evidence_label='posthoc_saved_data_diagnostic_no_new_simulation',
        source_run=str(RUN),summary=summary,rows=rows,
        limitations=['saved curvature has only 200 samples, not 1001-point strict analytic audit',
            'physical support margin is a local-plane quasi-static diagnostic, not full contact/dynamic safety',
            'slope and support use bilinear live-grid normals and actual reference tangent yaw',
            'entering tolerances transiently is not navigation success',
            'no cmd_vel recording; observed odometry cannot identify command gain'],
        new_simulations=0, optimizer_updates=0)
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
