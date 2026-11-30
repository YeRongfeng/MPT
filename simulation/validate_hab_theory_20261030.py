"""Validate frozen theoretical parameters, without fitting or changing labels."""
import argparse
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from geometry.scout import SCOUT_GEOMETRY, support_margin
from simulation.hab_operational_calibration_20261029 import ROOT, RUN, plane_accept, write
from simulation.search_hab_physical_axes_20261029 import queries, cyclic_sdf, confusion

OUT=ROOT/'simulation/diagnostics/hab_theory_validation_20261030'
THEORY=ROOT/'simulation/diagnostics/hab_theory_20261029'


def theoretical_geometry():
    p=json.loads((THEORY/'result.json').read_text())['rounded_effective_working_point']
    assert abs(p['h_m']-SCOUT_GEOMETRY.com_height_flat_ground_m)<1e-10
    return replace(SCOUT_GEOMETRY,wheelbase_m=2*p['a_effective_m'],track_m=2*p['b_effective_m'])


def physical_predictions(rows,refs,geometry):
    angles=sorted({r['angle_deg'] for r in rows});alpha=np.radians(angles)[:,None]
    normals=np.stack([np.sin(alpha),np.zeros_like(alpha),np.cos(alpha)],-1)
    yaw=-np.pi+np.arange(36)*2*np.pi/36
    sdf=cyclic_sdf(support_margin(normals,yaw,geometry)>0)
    ii,lo,w=queries(rows,refs,{a:i for i,a in enumerate(angles)})
    return ((1-w)*sdf[ii,lo]+w*sdf[ii,(lo+1)%36]).min(axis=1)>=.15


def score(accepted,observed,rows):
    m=confusion(np.array(accepted,dtype=bool),np.array(observed,dtype=bool))
    m.update(N=len(rows),accuracy=(m['TP']+m['TN'])/len(rows),
        fp_failure_reasons=dict(Counter(k for a,r,y in zip(accepted,rows,observed) if a and not y for k in r['failure_reasons'])))
    return m


def replay():
    OUT.mkdir(exist_ok=True)
    domains={};predictions={}
    paths=[('development200',RUN/'plane_trials.json','development'),
           ('known48',RUN/'second_plane_validation/plane_trials.json','validation'),
           ('known64',RUN/'physical_axes_search/fresh_validation/plane_trials.json','validation')]
    new_geometry=theoretical_geometry()
    previous_geometry=replace(SCOUT_GEOMETRY,wheelbase_m=.262,track_m=.304)
    physical_reasons={'spontaneous_motion_during_settle','attitude_instability','braking_or_slip','early_safety_stop'}
    for name,path,stage in paths:
        p=json.loads(path.read_text());rows=[r for r in p['trials'] if r['stage']==stage]
        refs=p['flat_references'];observed=[r['passed'] for r in rows]
        physical=[not(physical_reasons & set(r['failure_reasons'])) for r in rows]
        methods={
            'original_15_8_15':[plane_accept(r,[15.,8.,15.],refs) for r in rows],
            'previous_corrected_0131_0152':physical_predictions(rows,refs,previous_geometry),
            'theory_0132_0123':physical_predictions(rows,refs,new_geometry)}
        domains[name]={k:dict(operational=score(a,observed,rows),
            support_slip_components=score(a,physical,rows)) for k,a in methods.items()}
        predictions[name]=[dict(trial_id=r['trial_id'],observed_pass=r['passed'],
            predictions={k:bool(a[i]) for k,a in methods.items()}) for i,r in enumerate(rows)]
    # Use the same full-map ESDF implementation and exact44 recorded paths.
    # This is a retrospective diagnostic, not fresh navigation or model training.
    import torch
    grid=np.load(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz')
    n=np.stack([grid[k] for k in ['normal_x','normal_y','normal_z']],-1)
    yaw=-np.pi+np.arange(36)*2*np.pi/36
    namespace=dict(torch=torch,np=np,math=math)
    exec((RUN/'frozen_esdf.py').read_text(),namespace)
    real=json.loads((RUN/'validation_result.json').read_text())
    frozen=json.loads((RUN/'validation/frozen_predictions.json').read_text())['predictions']['original']['rows']
    original={r['task_id']:r['accepted'] for r in frozen};rows=real['observations']
    accepted_methods={'original_15_8_15':[original[r['task_id']] for r in rows]}
    for label,g in [('previous_corrected_0131_0152',previous_geometry),('theory_0132_0123',new_geometry)]:
        safe=(support_margin(n[...,None,:],yaw,g)>0).astype(np.float32)
        esdf=namespace['generate_sdf_from_yaw_stability'](safe,voxel_size_xy=float(grid['x'][1]-grid['x'][0]),yaw_weight=1.4)
        wrapped=np.concatenate([esdf[:,:,-1:],esdf,esdf[:,:,:1]],axis=2);accepted=[]
        for row in rows:
            plan=json.loads((RUN/'validation/plans/calibration_reference'/f'task_{row["task_id"]:03d}.json').read_text())
            p=np.array(plan['path'])
            coords=np.array([(p[:,1]-grid['y'][0])/(grid['y'][1]-grid['y'][0]),
                (p[:,0]-grid['x'][0])/(grid['x'][1]-grid['x'][0]),((p[:,2]+np.pi)%(2*np.pi))*36/(2*np.pi)+1])
            margin=map_coordinates(wrapped,coords,order=1,mode='nearest')
            accepted.append(bool(margin.min()>=.15))
        accepted_methods[label]=accepted
    domains['known_map44']={k:dict(operational=score(a,[r['passed'] for r in rows],rows)) for k,a in accepted_methods.items()}
    result=dict(evidence_label='retrospective_common_execution_replay_not_new_simulation_or_fresh_holdout',
        parameters=json.loads((THEORY/'result.json').read_text())['rounded_effective_working_point'],domains=domains,
        physical_component_definition=sorted(physical_reasons),operational_labels_unchanged=True,
        no_fit=True,production_changed=False,
        limits='Step command records do not enforce the dynamic theory profile; physical components are diagnostics, not relabelled validation of tipping alone.')
    write(OUT/'existing_data_result.json',result);write(OUT/'existing_predictions.json',predictions)
    print(json.dumps(result,indent=2))


def prepare():
    OUT.mkdir(exist_ok=True);destination=OUT/'wrench_validation';destination.mkdir(exist_ok=False)
    theory=json.loads((THEORY/'result.json').read_text());g=theoretical_geometry();h=theory['physical_model']['h_m']
    cx,cy=theory['physical_model']['com_base_xyz_m'][:2]
    raw=[]
    for angle in [20.,28.,32.,36.,40.,44.,48.,52.]:
        for j,heading in enumerate(range(0,360,45)):
            q=np.tan(np.radians(angle))*np.array([np.cos(np.radians(heading)),-np.sin(np.radians(heading))])
            pg=np.array([cx,cy])+h*q
            r=dict(stage='validation',angle_deg=angle,heading_plane_deg=float(heading),yaw_moment_sign=1 if j%2 else -1,
                static_projection_m=pg.tolist())
            refs={'hold':{'yaw':[0.]}};query=dict(r,mode='hold')
            p=physical_predictions([query],refs,g)[0]
            r['predictions']=dict(original_15_8_15=plane_accept(query,[15.,8.,15.],refs),
                previous_corrected_0131_0152=bool(physical_predictions([query],refs,replace(SCOUT_GEOMETRY,wheelbase_m=.262,track_m=.304))[0]),
                theory_pipeline=bool(p),theory_continuous=bool(abs(pg[0])<.132 and abs(pg[1])<.123))
            raw.append(r)
    np.random.default_rng(20261030).shuffle(raw)
    flats=[dict(stage='flat_reference',angle_deg=0.,heading_plane_deg=0.,yaw_moment_sign=sy,
                flat_accel_sign=[sx,sy],predictions=dict(original_15_8_15=True,previous_corrected_0131_0152=True,theory_pipeline=True,theory_continuous=True))
           for sx,sy in [(-1,-1),(-1,1),(1,-1),(1,1)]]
    scope=dict(evidence_label='prospective_frozen_equivalent_inertial_wrench_validation_not_navigation',
        cases_selection='8 slope levels x8 headings, fixed before outcomes;4 flat load preflights excluded from scored64',
        physical_geometry_friction_gravity_unchanged=True,force_reference='world-frame force at COG, reference_point zero; SetForce/SetTorque API source checked',
        test='zero wheel-speed hold plus slowly ramped equivalent -m*a and -M at COM; static equilibrium proxy for theoretical dynamic loads',
        settle_s=1.5,ramp_s=2.,hold_s=3.,ramp_steps=20,
        max_settle_drift_m=.05,max_settle_speed_mps=.03,max_loaded_drift_m=.1,
        max_loaded_yaw_error_deg=10.,max_plane_relative_tilt_deg=20.,max_terminal_speed_mps=.05,
        early_distance_m=.75,early_tilt_deg=45.,batch_size=6,
        positive_label='holds the specified equivalent load within frozen drift/yaw/tilt/speed thresholds',
        decision='compare TP/TN/FP/FN; strict improvement requires TP>=original and FP<=original and one strict; do not refit',
        resources='one local CPU headless Gazebo,68 trials; no training, no GPU, no protected final access',
        limits='ODE pyramid can hold outside circular sufficient bounds. Load equilibrium is not closed-loop navigation or a complete skid-steer dynamic test.')
    write(destination/'plan.json',dict(scope=scope,theory=theory,cases=flats+raw))
    write(destination/'frozen_parameters.json',theory['rounded_effective_working_point'])
    (destination/'source_robot.urdf').write_text((THEORY/'robot.urdf').read_text())
    print(json.dumps(dict(cases=68,new_scored=64,predicted_accepts={k:sum(r['predictions'][k] for r in raw) for k in raw[0]['predictions']}),indent=2))


def summarize():
    root=OUT/'wrench_validation';p=json.loads((root/'trials.json').read_text())
    assert p['complete'] and len(p['trials'])==68
    plan=json.loads((root/'plan.json').read_text())
    assert all(r['trial_id']==i and r['angle_deg']==plan['cases'][i]['angle_deg'] and
               r['heading_plane_deg']==plan['cases'][i]['heading_plane_deg'] and r['valid_reset']
               for i,r in enumerate(p['trials']))
    rows=[r for r in p['trials'] if r['stage']=='validation'];assert len(rows)==64
    metrics={key:score([r['predictions'][key] for r in rows],[r['passed'] for r in rows],rows) for key in rows[0]['predictions']}
    old=metrics['original_15_8_15'];new=metrics['theory_continuous']
    strict=(new['TP']>=old['TP'] and new['FP']<=old['FP'] and (new['TP']>old['TP'] or new['FP']<old['FP']))
    result=dict(evidence_label='prospective_equivalent_load_equilibrium_validation_not_navigation',metrics=metrics,
        complete=True,strict_Pareto_improvement_vs_original=strict,parameters_frozen=True,refitted=False,
        failure_reasons=dict(Counter(s for r in rows for s in r['failure_reasons'])),
        support_tilt_failures=sum('attitude_instability' in r['failure_reasons'] for r in rows),
        actual_load_test=True,closed_loop_navigation_test=False,production_changed=False)
    # Secondary equation replay: the complete force allocation already derived
    # on29Oct, without compressing its feasible region to a rectangle. This is
    # supplementary retrospective analysis and is NOT the frozen primary gate.
    theory=plan['theory'];model=theory['physical_model'];mu=theory['friction_model']['effective_inscribed_circle_mu']
    a0=model['a_physical_m'];b0=model['b_physical_m'];h=model['h_m'];mass=model['mass_kg']
    com=np.array([*model['com_base_xyz_m'][:2],h])
    contacts=np.array([[sx*a0,sy*b0,0.] for sx,sy in [(-1,-1),(-1,1),(1,-1),(1,1)]])
    predictions=[];robust_predictions=[];details=[]
    gravity=theory['friction_model']['gravity_mps2']
    for row in rows:
        angle=math.radians(row['angle_deg']);heading=math.radians(row['heading_plane_deg'])
        q=np.tan(angle)*np.array([math.cos(heading),-math.sin(heading)])
        s=1/math.cos(angle)
        profile=theory['operating_design_conditions'];bounds=theory['xy_curvature_lifted_wrench_profile']
        ax=profile['max_longitudinal_accel_mps2'];ay=profile['max_tangent_speed_mps']**2*profile['max_xy_curvature_m_inv']*s
        demand=np.abs(q)+np.array([ax,ay])*s/gravity
        pg=com[:2]+h*q
        pressure_bounds=np.abs(pg)+np.array([h*ax+bounds['torque_bounds_nm']['y']/mass,
            h*ay+bounds['torque_bounds_nm']['x']/mass])*s/gravity
        robust=(np.linalg.norm(demand)<=bounds['available_translation_mu'] and
                pressure_bounds[0]<=a0 and pressure_bounds[1]<=b0)
        force=np.r_[mass*(np.array(row['virtual_acceleration_body_mps2'])-gravity*math.cos(angle)*q),mass*gravity*math.cos(angle)]
        moment=np.array(row['target_inertia_moment_body_nm'])
        pressure=np.array([com[0]-(h*force[0]+moment[1])/force[2],com[1]+(moment[0]-h*force[1])/force[2]])
        ratio=None;accepted=False
        if abs(pressure[0])<a0 and abs(pressure[1])<b0:
            normal=force[2]*(1+contacts[:,0]*pressure[0]/a0**2)*(1+contacts[:,1]*pressure[1]/b0**2)/4
            forces=np.c_[normal[:,None]*force[:2]/force[2],normal]
            base=np.cross(contacts-com,forces).sum(0)
            delta=contacts[:,:2]-pressure
            k=(moment[2]-base[2])/float((normal*(delta*delta).sum(1)).sum())
            forces[:,:2]+=k*normal[:,None]*np.c_[-delta[:,1],delta[:,0]]
            assert np.linalg.norm(forces.sum(0)-force)<1e-8 and np.linalg.norm(np.cross(contacts-com,forces).sum(0)-moment)<1e-8
            ratio=float((np.linalg.norm(forces[:,:2],axis=1)/normal).max())
            accepted=ratio<=mu
        predictions.append(accepted)
        assert not robust or accepted, 'Robust theoretical bound disagrees with constructed feasible contact forces'
        robust_predictions.append(bool(robust))
        details.append(dict(trial_id=row['trial_id'],accepted=accepted,robust_envelope_accepted=bool(robust),pressure_center_m=pressure.tolist(),max_contact_friction_ratio=ratio))
    result['secondary_full_wrench_model']=dict(
        evidence_label='supplementary_equation_replay_not_frozen_primary_gate_or_new_parameter_selection',
        metrics=score(predictions,[r['passed'] for r in rows],rows),no_fitted_coefficients=True)
    result['secondary_full_robust_envelope']=dict(
        evidence_label='supplementary_replay_of_preexisting_theory_equations_not_primary_gate',
        metrics=score(robust_predictions,[r['passed'] for r in rows],rows),
        criterion='same29Oct conservative force/moment inequalities evaluated at each pose, without the inscribed rectangle approximation',
        no_fitted_coefficients=True)
    write(OUT/'secondary_full_wrench_predictions.json',details)
    write(OUT/'wrench_result.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['replay','prepare','summarize']);args=p.parse_args()
    {'replay':replay,'prepare':prepare,'summarize':summarize}[args.action]()
