"""Shared CPU constrained B-spline fitter; never modifies source maps/paths.

The lazy Stage-1 loader and offline diagnostics use the same solver.
"""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
from scipy.optimize import minimize
import torch

from boundary_constrained_path import BoundaryConstrainedPathRepresentation, _polyline_sample, canonical_parameter_map
from bspline_utils import create_bspline_geometry_matrices, cubic_curvature_extrema
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG, STABILITY_MAP_FILENAME


FREE = np.arange(2,24)


def geometry(controls, matrices, chord):
    basis,first,second,_ = matrices
    velocity,acceleration = first@controls,second@controls
    speed = np.linalg.norm(velocity,axis=1)
    cross = velocity[:,0]*acceleration[:,1]-velocity[:,1]*acceleration[:,0]
    curvature = np.abs(cross)/np.maximum(speed,1e-12)**3/chord
    return basis@controls,velocity,curvature


def optimize_controls(initial,target,basis,matrices,chord,limit,world=None):
    first,second = matrices[1:3]
    position_free = basis[:,FREE]
    fixed_target = target-basis[:,[0,1,24,25]]@initial[[0,1,24,25]]
    first_free,second_free = first[:,FREE],second[:,FREE]
    first_fixed = first[:,[0,1,24,25]]@initial[[0,1,24,25]]
    second_fixed = second[:,[0,1,24,25]]@initial[[0,1,24,25]]
    initial_speed = np.linalg.norm(first@initial,axis=1)
    constraint_scale = chord*np.maximum(initial_speed**3,1e-3)
    # Same 1mm/200-point geometric degeneracy scale as the existing cost.
    minimum_speed = SAFETY_COST_CONFIG.curvature_min_segment_meters*199/chord

    def objective(x):
        error = position_free@x.reshape(22,2)-fixed_target
        return .5*np.mean(np.sum(error**2,axis=1))*chord**2, (position_free.T@error/len(error)*chord**2).ravel()

    def constraints(x):
        free = x.reshape(22,2)
        v,a = first_free@free+first_fixed,second_free@free+second_fixed
        speed = np.linalg.norm(v,axis=1)
        cross = v[:,0]*a[:,1]-v[:,1]*a[:,0]
        values = np.r_[(limit*chord*speed**3-cross)/constraint_scale,
                       (limit*chord*speed**3+cross)/constraint_scale,
                       speed**2-minimum_speed**2]
        dx = first_free*a[:,1,None]-second_free*v[:,1,None]
        dy = second_free*v[:,0,None]-first_free*a[:,0,None]
        cross_jac = np.stack([dx,dy],axis=2).reshape(len(v),44)
        speed_jac = np.stack([v[:,0,None]*first_free,v[:,1,None]*first_free],axis=2).reshape(len(v),44)
        cube_jac = 3*speed[:,None]*speed_jac
        jac = np.concatenate([(limit*chord*cube_jac-cross_jac)/constraint_scale[:,None],
                              (limit*chord*cube_jac+cross_jac)/constraint_scale[:,None],
                              2*speed_jac],axis=0)
        if world is not None:
            cost_map,rotation,start = world
            position = matrices[0][:,FREE]@free+matrices[0][:,[0,1,24,25]]@initial[[0,1,24,25]]
            physical_position = position@rotation.T*chord+start
            physical_velocity = v@rotation.T
            poses = torch.tensor(np.c_[physical_position,np.arctan2(physical_velocity[:,1],physical_velocity[:,0])],
                                 dtype=torch.float32,requires_grad=True)
            margin = _sample_cost_map_at_xy_yaw(poses[None,:,:2],poses[None,:,2],cost_map,MAP_CONFIG.cost_map_info(),'cpu')[0]
            gradient = torch.autograd.grad(margin.sum(),poses)[0].detach().numpy()
            bx = matrices[0][:,FREE]
            co,si=rotation[0,0],rotation[1,0]
            x_jac = np.stack([co*bx,-si*bx],axis=2).reshape(len(v),44)*chord
            y_jac = np.stack([si*bx,co*bx],axis=2).reshape(len(v),44)*chord
            yaw_jac = np.stack([-v[:,1,None]*first_free,v[:,0,None]*first_free],axis=2).reshape(len(v),44)/np.maximum(speed[:,None]**2,1e-12)
            stability_jac = gradient[:,0,None]*x_jac+gradient[:,1,None]*y_jac+gradient[:,2,None]*yaw_jac
            values = np.r_[values,margin.detach().numpy()-SAFETY_COST_CONFIG.d_safe_meters-1e-5]
            jac = np.r_[jac,stability_jac]
        return values,jac

    result = minimize(lambda x:objective(x)[0],initial[FREE].ravel(),
        jac=lambda x:objective(x)[1],method='SLSQP',
        constraints={'type':'ineq','fun':lambda x:constraints(x)[0],
                     'jac':lambda x:constraints(x)[1]},
        options={'ftol':1e-11,'maxiter':150,'disp':False})
    controls = initial.copy();controls[FREE] = result.x.reshape(22,2)
    return controls,result


def fit_constrained_path(path,env,representation,matrices,limit,*,visualization=None,cost_map=None):
    started = time.monotonic()
    start,goal = path[0,:3],path[-1,:3]
    chord_vector = goal[:2]-start[:2];chord = float(np.linalg.norm(chord_vector))
    theta = np.arctan2(chord_vector[1],chord_vector[0]);co,si=np.cos(theta),np.sin(theta)
    rotation = np.array([[co,-si],[si,co]])
    directions = [torch.tensor([[np.cos(p[2]-theta),np.sin(p[2]-theta)]],dtype=torch.float64)
                  for p in (start,goal)]
    start_t,goal_t = [torch.tensor(p[None],dtype=torch.float32) for p in (start,goal)]
    state,baseline_diagnostics = representation.fit_demonstration(path)
    with torch.no_grad():
        physical_controls = representation.decode_control_points(state[None],start_t,goal_t)[0].double().numpy()
    controls = (physical_controls-start[:2])@rotation/chord
    # Restore exact boundary controls in float64; interior variables alone are optimized.
    controls[0]=0.;controls[1]=directions[0].numpy()[0]/representation.beta
    controls[-1]=[1.,0.];controls[-2]=np.array([1.,0.])-directions[1].numpy()[0]/representation.beta
    _,length = _polyline_sample(path[:,:2],np.linspace(0,1,50))
    target,_ = _polyline_sample(path[:,:2],canonical_parameter_map(np.linspace(0,1,50),chord/length))
    target = (target-start[:2])@rotation/chord
    audit_u = np.linspace(0,1,10001)
    knots = matrices['audit'][3]
    collocation_u = np.unique(np.r_[np.linspace(0,1,201), knots])
    records=[]
    # Previous round-trip measurements were up to ~5e-5 in curvature.
    # This tightens the solver target, not the 1.6 acceptance threshold.
    numerical_guard = 1e-4
    if cost_map is None:
        with np.load(env/STABILITY_MAP_FILENAME) as cache:
            cost_map = torch.from_numpy(cache['cost_map'])
    _, baseline_native_curvature = cubic_curvature_extrema(physical_controls, knots)
    eps = SAFETY_COST_CONFIG.hard_constraint_epsilon
    needs_fit = max(baseline_diagnostics.max_curvature, baseline_native_curvature.max()) > limit + eps
    if not needs_fit:
        xy = matrices['audit'][0] @ physical_controls
        velocity = matrices['audit'][1] @ physical_controls
        yaw = np.arctan2(velocity[:, 1], velocity[:, 0])
        margin = _sample_cost_map_at_xy_yaw(
            torch.tensor(xy[None], dtype=torch.float32), torch.tensor(yaw[None], dtype=torch.float32),
            cost_map, MAP_CONFIG.cost_map_info(), 'cpu')
        needs_fit = margin.min().item() < SAFETY_COST_CONFIG.d_safe_meters - eps
    if needs_fit:
        # Numerical guard only; the reported acceptance threshold stays at limit.
        for round_index in range(5):
            from scipy.interpolate import BSpline
            spline = BSpline(knots,np.eye(26),3)
            collocation = (spline(collocation_u),spline.derivative(1)(collocation_u),
                           spline.derivative(2)(collocation_u),knots)
            controls,result = optimize_controls(controls,target,matrices['fit'][0],collocation,chord,limit-numerical_guard,
                                               world=(cost_map,rotation,start[:2]))
            _,_,curvature = geometry(controls,matrices['audit'],chord)
            with torch.no_grad():
                encoded = representation.encode_canonical_controls(torch.tensor(controls[None]),*directions).float()
                decoded = representation.decode_control_points(encoded,start_t,goal_t)[0].double().numpy()
            peak_u, peak_k = cubic_curvature_extrema(decoded, knots)
            decoded_position,decoded_velocity,decoded_curvature = geometry((decoded-start[:2])@rotation/chord,matrices['audit'],chord)
            decoded_position = decoded_position@rotation.T*chord+start[:2]
            decoded_velocity = decoded_velocity@rotation.T
            decoded_yaw = np.arctan2(decoded_velocity[:,1],decoded_velocity[:,0])
            dense_margin = _sample_cost_map_at_xy_yaw(torch.tensor(decoded_position[None],dtype=torch.float32),
                torch.tensor(decoded_yaw[None],dtype=torch.float32),cost_map,MAP_CONFIG.cost_map_info(),'cpu')[0].numpy()
            records.append({'round':round_index,'solver_success':bool(result.success),
                            'message':result.message,'iterations':int(result.nit),
                            'collocation_count':len(collocation_u),'audit_max':float(curvature.max()),
                            'float32_roundtrip_audit_max':float(decoded_curvature.max()),
                            'native_max_curvature':float(peak_k.max()),
                            'numerical_guard':numerical_guard,'dense_stability_margin_min':float(dense_margin.min())})
            if (max(decoded_curvature.max(), peak_k.max())<=limit+SAFETY_COST_CONFIG.hard_constraint_epsilon
                    and dense_margin.min()>=SAFETY_COST_CONFIG.d_safe_meters-SAFETY_COST_CONFIG.hard_constraint_epsilon):
                break
            numerical_guard = max(numerical_guard,float(decoded_curvature.max()-curvature.max())+2e-6)
            # Add local peaks detected by the denser independent audit, not all 10001 nodes.
            local = np.flatnonzero((curvature[1:-1]>=curvature[:-2]) & (curvature[1:-1]>=curvature[2:]))+1
            violating = local[curvature[local]>limit-numerical_guard]
            minima = np.flatnonzero((dense_margin[1:-1]<=dense_margin[:-2]) & (dense_margin[1:-1]<=dense_margin[2:]))+1
            minima = minima[dense_margin[minima]<SAFETY_COST_CONFIG.d_safe_meters+1e-5]
            collocation_u = np.unique(np.r_[collocation_u,audit_u[violating],audit_u[minima],
                                             peak_u[peak_k > limit-numerical_guard]])
    with torch.no_grad():
        fitted = representation.encode_canonical_controls(torch.tensor(controls[None]),*directions).float()
        roundtrip_controls = representation.decode_control_points(fitted,start_t,goal_t)[0].double().numpy()
        audit_1001 = float(representation.audit_curvature(fitted[None] if fitted.ndim==2 else fitted,start_t,goal_t).max())
        endpoint_errors = representation.endpoint_yaw_errors(fitted,start_t,goal_t)
    roundtrip_normalized = (roundtrip_controls-start[:2])@rotation/chord
    position,velocity,curvature = geometry(roundtrip_normalized,matrices['audit'],chord)
    _, native_curvature = cubic_curvature_extrema(roundtrip_controls, knots)
    physical_position = position@rotation.T*chord+start[:2]
    reference,_ = _polyline_sample(path[:,:2],canonical_parameter_map(audit_u,chord/length))
    deviation = np.linalg.norm(physical_position-reference,axis=1)
    # Recheck the pre-existing legacy stability field, not a new 3-D safety criterion.
    physical_velocity = velocity@rotation.T
    yaw = np.arctan2(physical_velocity[:,1],physical_velocity[:,0])
    margin = _sample_cost_map_at_xy_yaw(torch.tensor(physical_position[None],dtype=torch.float32),
        torch.tensor(yaw[None],dtype=torch.float32),cost_map,MAP_CONFIG.cost_map_info(),'cpu')
    original_margin = _sample_cost_map_at_xy_yaw(torch.tensor(path[None,:,:2],dtype=torch.float32),
        torch.tensor(path[None,:,2],dtype=torch.float32),cost_map,MAP_CONFIG.cost_map_info(),'cpu')
    eps = SAFETY_COST_CONFIG.hard_constraint_epsilon
    # Optional diagnostic export; never writes fitted labels back to the dataset.
    if visualization is not None:
        visualization.update(baseline_controls=physical_controls,
                             candidate_controls=roundtrip_controls,
                             candidate_state=fitted[0].numpy())
    return {'environment':env.name,'baseline_max_curvature':baseline_diagnostics.max_curvature,
        'baseline_fit_rmse_m':baseline_diagnostics.control_reconstruction_rmse,
        'candidate_max_curvature_1001':audit_1001,'candidate_max_curvature_10001':float(curvature.max()),
        'candidate_max_curvature_native':float(native_curvature.max()),
        'curvature_ok':bool(max(curvature.max(), audit_1001, native_curvature.max())<=limit+eps),
        'position_rmse_m':float(np.sqrt(np.mean(deviation**2))),
        'position_max_deviation_m':float(deviation.max()),
        'minimum_geometric_speed':float(np.linalg.norm(velocity,axis=1).min()*chord),
        'endpoint_position_error_m':float(np.max(np.linalg.norm(physical_position[[0,-1]]-path[[0,-1],:2],axis=1))),
        'endpoint_yaw_error_rad':max(float(v.max()) for v in endpoint_errors),
        'legacy_stability_margin_min_m':float(margin.min()),
        'original_saved_point_stability_margin_min_m':float(original_margin.min()),
        'legacy_stability_ok':bool(float(margin.min())>=SAFETY_COST_CONFIG.d_safe_meters-eps),
        'boundary_ok':bool((np.abs(physical_position)<=MAP_CONFIG.half_extent-MAP_CONFIG.resolution+eps).all()),
        'seconds':time.monotonic()-started,'optimization_rounds':records}


def diagnostic_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=10)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    representation=BoundaryConstrainedPathRepresentation()
    matrices={'fit':create_bspline_geometry_matrices(50,26,3),
              'audit':create_bspline_geometry_matrices(10001,26,3)}
    rows=[]
    for env in sorted((Path(__file__).resolve().parents[1]/'data/forest/train').glob('env*'))[:args.count]:
        with (env/'path_0.p').open('rb') as stream:path=np.asarray(pickle.load(stream)['path'],dtype=np.float32)
        row=fit_constrained_path(path,env,representation,matrices,SAFETY_COST_CONFIG.curvature_limit)
        rows.append(row)
        with (args.output_dir/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps({k:row[k] for k in ('environment','baseline_max_curvature','candidate_max_curvature_10001',
            'curvature_ok','position_rmse_m','position_max_deviation_m','legacy_stability_ok','seconds')}),flush=True)
    summary={'evidence_label':'train_only_fitting_diagnostic_not_training_or_dataset_replacement',
        'count':len(rows),'limit':SAFETY_COST_CONFIG.curvature_limit,
        'baseline_curvature_pass':sum(r['baseline_max_curvature']<=1.600001 for r in rows),
        'candidate_curvature_pass':sum(r['curvature_ok'] for r in rows),
        'candidate_curvature_stability_boundary_pass':sum(r['curvature_ok'] and r['legacy_stability_ok'] and r['boundary_ok'] for r in rows),
        'candidate_rmse_median_m':float(np.median([r['position_rmse_m'] for r in rows])),
        'candidate_max_deviation_max_m':max(r['position_max_deviation_m'] for r in rows),
        'endpoint_yaw_error_max_rad':max(r['endpoint_yaw_error_rad'] for r in rows),
        'endpoint_position_error_max_m':max(r['endpoint_position_error_m'] for r in rows),
        'total_seconds':sum(r['seconds'] for r in rows),'production_modified':False,'dataset_modified':False}
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':diagnostic_main()
