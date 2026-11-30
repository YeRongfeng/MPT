"""Post-hoc diagnosis of saved references/odometry, without new replay."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'simulation/ros_ws/runtime/forest_hab_teb100_repeat3_20261103'
OUT = ROOT/'simulation/diagnostics/teb100_path_adherence_20261104'
METHODS = ['path_meanflow','uneven_planner','t_hybrid_astar','neural_astar']


def point_to_polyline(points, polyline):
    points = np.asarray(points,dtype=float); polyline = np.asarray(polyline,dtype=float)
    if len(polyline) == 1:
        return np.linalg.norm(points-polyline[0],axis=1)
    start = polyline[:-1]; delta = np.diff(polyline,axis=0)
    denominator = np.square(delta).sum(axis=1)
    parts = []
    for block in np.array_split(points,max(1,math.ceil(len(points)/256))):
        numerator = ((block[:,None]-start[None])*delta[None]).sum(axis=2)
        fraction = np.divide(numerator,denominator[None],out=np.zeros_like(numerator),where=denominator[None]>1e-12)
        projection = start[None]+fraction.clip(0,1)[...,None]*delta[None]
        parts.append(np.linalg.norm(block[:,None]-projection,axis=2).min(axis=1))
    return np.concatenate(parts)


def odom10hz(samples):
    selected = []; previous = -math.inf
    for sample in samples:
        if sample['stamp_s']-previous >= .1-1e-6:
            selected.append(sample); previous=sample['stamp_s']
    if selected and selected[-1] is not samples[-1]: selected.append(samples[-1])
    return selected


def med(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return float(np.median(values)) if values else None


def main():
    OUT.mkdir(exist_ok=False)
    summaries={}; records=[]
    for method in METHODS:
        current=[]
        for replay in range(3):
            files=sorted((RUN/f'executions/repeat_{replay}'/method).glob('task_*.json'))
            for file in files:
                row=json.loads(file.read_text()); tid=row['task_id']
                plan=json.loads((RUN/'plans'/method/file.name).read_text())
                reference=np.asarray(plan['path'],dtype=float)[:,:2]
                samples=odom10hz(row['samples'])
                xy=np.asarray([[s['x'],s['y']] for s in samples])
                distances=point_to_polyline(xy,reference) if len(xy) else np.asarray([])
                if row['status']=='succeeded':category='succeeded'
                elif not row['endpoint_position_pass']:category='final_position_outside035'
                elif not row['endpoint_yaw_pass']:category='position_inside035_yaw_outside035'
                else:category='both_endpoint_tests_pass_but_action_failed'
                tail=[s for s in samples if s['stamp_s'] >= samples[-1]['stamp_s']-10.] if samples else []
                tail_xy=np.asarray([[s['x'],s['y']] for s in tail])
                tail_length=float(np.linalg.norm(np.diff(tail_xy,axis=0),axis=1).sum()) if len(tail_xy)>1 else None
                record=dict(method=method,replay=replay,task_id=tid,status=row['status'],category=category,
                    timed_out=row['timed_out'],endpoint_error_m=row['endpoint_error_m'],
                    endpoint_yaw_error_rad=row['endpoint_yaw_error_rad'],move_base_succeeded=row['move_base_succeeded'],
                    rmse_full100hz_m=row['tracking_rmse_m'],
                    distance_p95_10hz_m=float(np.quantile(distances,.95)) if len(distances) else None,
                    sample_fraction_farther_than05m_10hz=float((distances>.5).mean()) if len(distances) else None,
                    max_distance_full100hz_m=row['tracking_max_error_m'],
                    actual_over_reference_length=row['actual_path_length_m']/row['reference_path_length_m'],
                    tilt_over90deg=max(row['max_abs_roll_rad'],row['max_abs_pitch_rad'])>math.pi/2,
                    final10s_path_length_10hz_m=tail_length)
                current.append(record); records.append(record)
        successes=[r for r in current if r['status']=='succeeded']; failures=[r for r in current if r['status']!='succeeded']
        summaries[method]=dict(executed=len(current),successes=len(successes),failures=len(failures),
            final_state_categories=dict(Counter(r['category'] for r in current)),
            failed_but_move_base_reported_success=sum(r['move_base_succeeded'] for r in failures),
            timeouts=sum(r['timed_out'] for r in current),
            all_execution_median_rmse_m=med(current,'rmse_full100hz_m'),
            successful_execution_median_rmse_m=med(successes,'rmse_full100hz_m'),
            all_execution_median_p95_distance_m=med(current,'distance_p95_10hz_m'),
            successful_execution_median_p95_distance_m=med(successes,'distance_p95_10hz_m'),
            successful_execution_median_sample_fraction_outside05m=med(successes,'sample_fraction_farther_than05m_10hz'),
            successful_execution_median_actual_reference_length_ratio=med(successes,'actual_over_reference_length'),
            failed_with_tilt_over90deg=sum(r['tilt_over90deg'] for r in failures),
            failed_final10s_travel_under02m=sum(r['final10s_path_length_10hz_m'] is not None and r['final10s_path_length_10hz_m']<=.2 for r in failures))
        print(method,json.dumps(summaries[method]),flush=True)
    matched={}
    with (RUN/'per_task_results.csv').open() as f:
        tasks=list(csv.DictReader(f))
    own={int(r['task_id']):int(r['success_count']) for r in tasks if r['method']=='path_meanflow'}
    for method in METHODS[1:]:
        shared=[r for r in tasks if r['method']==method and r['found']=='True']
        matched[method]=dict(common_generated_tasks=len(shared),task_replays=3*len(shared),
            MPT_successes=sum(own[int(r['task_id'])] for r in shared),baseline_successes=sum(int(r['success_count']) for r in shared))
    result=dict(evidence_label='post_hoc_execution_diagnosis_not_new_validation_or_causal_attribution',
        reference_run=str(RUN),methods=summaries,common_generated_task_comparison=matched,
        measurement='Original saved-reference XY vs measured odometry; 100Hz saved RMSE, p95/fractions sampled at10Hz',
        limitations=['No TEB local_plan trajectories or synchronized cmd_vel were recorded',
            'Observed vehicle deviation cannot distinguish TEB path changes from execution/slip errors',
            '0.5m distance and final10s travel thresholds are post-hoc diagnostic descriptors only',
            'Final-state failure categories describe outcomes, not unique physical causes'],new_replays=0)
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'per_execution.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print('common_generated',json.dumps(matched),flush=True)


if __name__=='__main__':main()
