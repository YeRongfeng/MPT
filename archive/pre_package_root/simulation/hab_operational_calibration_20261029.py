"""Freeze an operational calibration against the original15:8:15 predicate.

Effective legacy ratios are not Scout body dimensions. No production settings
or training labels are changed by this diagnostic.
"""
import argparse
import ast
import json
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'simulation/diagnostics/hab_operational_calibration_20261029'
COMMANDS = {'hold':[0.,0.], 'straight04':[.4,0.], 'straight08':[.8,0.],
            'left08':[.8,.1], 'right08':[.8,-.1]}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def scope():
    return dict(evidence_label='operational_effective_ratio_calibration_not_final',
        original_parameters=[15.,8.,15.], parameter_semantics='legacy h/min_edge/max_edge effective ratios; not physical body x/y half-spans',
        physical_geometry_changed=False,h_fixed=15.,
        candidate_min_edges=list(np.arange(4.,12.01,.25)),
        candidate_max_edges=list(np.arange(8.,18.01,.25)),
        fit_rule='Among candidates retaining at least the original number of observed passes, minimize accepted observed failures, then maximize accepted passes, then choose closest original ratios. Require strict Pareto improvement over15:8:15.',
        heldout_rule='Freeze before new40 real-map routes. Candidate accepted-failures no greater and accepted-passes no smaller than baseline, at least one strict improvement. Otherwise not admitted.',
        independent_validation='new outer-map reference routes, never used for fit; no tuning using these outcomes',
        plane_angles_deg=[20.,28.,34.,40.,45.], plane_headings_deg=list(range(0,360,45)),
        commands=COMMANDS,flat_reference_repeats=3,
        reset_mode='fresh robot and isolated command namespace each trial; restart Gazebo every6 trials; no live deletion or time reset',
        batch_size=6,
        max_flat_reference_spread_m=.1,
        settle_sim_s=1.5,drive_sim_s=3.,brake_sim_s=1.,sample_interval_wall_s=.02,
        max_settle_drift_m=.05,max_settle_speed_mps=.03,
        max_trace_error_m=.20,max_heading_error_deg=10.,max_plane_relative_tilt_deg=20.,
        max_brake_final_speed_mps=.05,early_stop_distance_m=5.,early_stop_tilt_deg=60.,
        yaw_bins=36,yaw_weight=1.4,stability_esdf_margin_m=.15,
        validation_controller='system upstreamTEB0.9.1',validation_via_point_sep_m=.2,
        validation_timeout_s=60.,validation_max_tracking_error_m=.5,
        validation_max_body_tilt_deg=60.,validation_goal_xy_m=.35,validation_goal_yaw_rad=.35,
        validation_terminal_abs_linear_mps=.1,validation_terminal_abs_yaw_rate_rps=.1,
        resources='one local CPU headless Gazebo;215 plane trials then40 short real-map routes; no training/GPU/final access',
        limits='Operational pass tolerances are predeclared engineering criteria, not universal safety. Calibration ranks screening ability; improved trained-model performance would require a subsequent controlled training comparison.')


def prepare():
    RUN.mkdir(exist_ok=True)
    assert not (RUN/'plane_trials.json').exists()
    contract=scope();rng=np.random.default_rng(20261029)
    reference=[dict(stage='flat_reference',angle_deg=0.,heading_plane_deg=0.,mode=mode,repeat=i)
               for mode in COMMANDS for i in range(3)]
    cases=[dict(stage='development',angle_deg=angle,heading_plane_deg=heading,mode=mode,repeat=0)
           for angle in contract['plane_angles_deg'] for heading in contract['plane_headings_deg']
           for mode in COMMANDS]
    rng.shuffle(cases)
    write(RUN/'scope.json',contract)
    write(RUN/'plane_plan.json',dict(scope=contract,cases=reference+cases))
    grid=np.load(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz')
    footprint=np.load(ROOT/'simulation/diagnostics/scout_parameters_20261016/map_my_scout_footprint.npz')
    assert np.array_equal(grid['x'],footprint['x']) and np.array_equal(grid['y'],footprint['y'])
    normals=np.stack([grid[k] for k in ['normal_x','normal_y','normal_z']],axis=-1)
    res=float(grid['x'][1]-grid['x'][0]);tasks=[];quotas=[0]*4
    bands=[(0.,10.),(10.,20.),(20.,27.),(27.,36.)]
    rng=np.random.default_rng(20261030)
    for proposal in range(40000):
        if min(quotas)==10:break
        band=int(np.argmin(quotas));slot=quotas[band]
        x,y=rng.uniform(-17.,17.,size=2)
        if max(abs(x),abs(y))<11.:continue
        theta=rng.uniform(-np.pi,np.pi)
        kappa=[0.,0.,.6,-.6,1.2,-1.2,.6,-.6,0.,0.][slot]
        length=4. if abs(kappa)<1. else 2.2
        distance=np.linspace(0.,length,200);yaw=theta+kappa*distance
        if kappa==0.:xy=np.c_[x+distance*np.cos(theta),y+distance*np.sin(theta)]
        else:xy=np.c_[x+(np.sin(yaw)-np.sin(theta))/kappa,y-(np.cos(yaw)-np.cos(theta))/kappa]
        if np.max(np.abs(xy))>18.5:continue
        col=np.rint((xy[:,0]-grid['x'][0])/res).astype(int)
        row=np.rint((xy[:,1]-grid['y'][0])/res).astype(int)
        yf=((yaw+np.pi)%(2*np.pi))*36/(2*np.pi);lo=np.floor(yf).astype(int)%36;hi=(lo+1)%36
        if not np.all(footprint['free_yaw'][row,col,lo] & footprint['free_yaw'][row,col,hi]):continue
        n=normals[row,col]
        if not np.isfinite(n).all():continue
        slope=np.degrees(np.arctan2(np.linalg.norm(n[:,:2],axis=-1),np.abs(n[:,2])))
        peak=float(slope.max())
        if not (bands[band][0]<=peak<bands[band][1]):continue
        yaw=(yaw+np.pi)%(2*np.pi)-np.pi
        tid=len(tasks);start=[float(x),float(y),float(theta)];goal=[float(xy[-1,0]),float(xy[-1,1]),float(yaw[-1])]
        task=dict(task_id=tid,start=start,goal=goal,slope_band=bands[band],reference_max_slope_deg=peak,
                  reference_curvature_m_inv=kappa,reference_length_m=length,proposal_id=proposal)
        tasks.append(task);quotas[band]+=1
        path=dict(**task,evidence_label=contract['evidence_label'],method='calibration_reference',found=True,
                  path=np.c_[xy,yaw].tolist(),curvature=np.full(200,abs(kappa)).tolist())
        write(RUN/'validation/plans/calibration_reference'/f'task_{tid:03d}.json',path)
    assert len(tasks)==40,quotas
    write(RUN/'validation/manifest.json',dict(evidence_label=contract['evidence_label'],tasks=tasks,
        methods=['calibration_reference'],grid_cache=str(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz'),
        selection='40 frozen outer-map routes; ten per predeclared slope band; full-bodyXY footprint clear; no candidate/outcome filtering'))
    source=(ROOT/'dataLoader_dit.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='compute_map_yaw_bins')
    (RUN/'frozen_legacy_predicate.py').write_text(ast.get_source_segment(source,node)+'\n')
    print(json.dumps(dict(root=str(RUN),plane_trials=len(reference+cases),heldout_routes=len(tasks),slope_band_counts=quotas),indent=2))


@lru_cache(maxsize=None)
def yaw_esdf(angle_deg, parameters):
    """Exact cyclic 36-bin ESDF for the old predicate on a uniform plane."""
    import torch
    h,a,b=parameters
    alpha=np.deg2rad(angle_deg)
    namespace={'torch':torch,'np':np,'SAFETY_COST_CONFIG':SimpleNamespace(
        stability_h_meters=h,stability_a_meters=a,stability_b_meters=b)}
    exec((RUN/'frozen_legacy_predicate.py').read_text(),namespace)
    safe=namespace['compute_map_yaw_bins'](torch.tensor([[np.sin(alpha)]],dtype=torch.float32),
        torch.zeros(1,1),torch.tensor([[np.cos(alpha)]],dtype=torch.float32),yaw_bins=36)[0,0].numpy()>.5
    if safe.all():return np.full(36,50.)
    if not safe.any():return np.full(36,-50.)
    ix=np.arange(36);delta=np.abs(ix[:,None]-ix[None,:]);dist=np.minimum(delta,36-delta)*(2*np.pi/36)*1.4
    return np.min(np.where(~safe[None,:],dist,np.inf),axis=1)-np.min(np.where(safe[None,:],dist,np.inf),axis=1)


def plane_accept(row, parameters, references):
    alpha=np.deg2rad(row['angle_deg']);phi=np.deg2rad(row['heading_plane_deg'])+np.asarray(references[row['mode']]['yaw'])
    # Ry(slope)Rz(plane heading) has actual XY azimuth atan2(sin(phi),cos(slope)cos(phi)).
    yaw=np.arctan2(np.sin(phi),np.cos(alpha)*np.cos(phi))
    index=((yaw+np.pi)%(2*np.pi))*36/(2*np.pi);low=np.floor(index).astype(int)%36;weight=index-np.floor(index)
    sdf=yaw_esdf(row['angle_deg'],tuple(parameters))
    return bool(np.min((1-weight)*sdf[low]+weight*sdf[(low+1)%36])>=.15)


def fit():
    payload=json.loads((RUN/'plane_trials.json').read_text());contract=payload['scope']
    rows=[row for row in payload['trials'] if row['stage']=='development']
    assert len(rows)==200 and all(r['valid_reset'] for r in rows)
    references=payload['flat_references'];observed=np.array([r['passed'] for r in rows])
    def counts(parameters):
        accepted=np.array([plane_accept(r,parameters,references) for r in rows])
        return dict(accepted_observed_pass=int((accepted&observed).sum()),
                    accepted_observed_fail=int((accepted&~observed).sum()),accepted=int(accepted.sum()))
    baseline=counts([15.,8.,15.]);best=None
    for a in contract['candidate_min_edges']:
        for b in contract['candidate_max_edges']:
            if a>b:continue
            params=[15.,float(a),float(b)];result=counts(params)
            if result['accepted_observed_pass']<baseline['accepted_observed_pass']:continue
            key=(result['accepted_observed_fail'],-result['accepted_observed_pass'],(a-8)**2+(b-15)**2)
            if best is None or key<best['key']:best=dict(parameters=params,development=result,key=key)
    improved=best['development']['accepted_observed_fail']<=baseline['accepted_observed_fail'] and (
        best['development']['accepted_observed_fail']<baseline['accepted_observed_fail'] or best['development']['accepted_observed_pass']>baseline['accepted_observed_pass'])
    result=dict(scope=contract,original=[15.,8.,15.],baseline_development=baseline,
        candidate=best,development_strict_Pareto_improvement=improved,
        fit_used_heldout_outcomes=False,meaning='effective legacy ratios; not body dimensions',admitted_for_production=False)
    write(RUN/'frozen_candidate.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','fit']);args=parser.parse_args()
    prepare() if args.action=='prepare' else fit()
