"""Lazy constrained targets and explicit Stage-1 sample rejection.

Original maps/paths are read-only. Expensive fits and numerical audit metrics
are cached together; admission is reapplied separately on every access.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import time
from scipy.optimize import minimize
from torch.utils.data import default_collate

from path_meanflow.geometry.demo_fit import _polyline_sample, canonical_parameter_map
from path_meanflow.geometry.bspline import create_bspline_geometry_matrices, cubic_curvature_extrema
from path_meanflow.geometry.canonical import canonicalize_trajectory, decanonicalize_trajectory
from path_meanflow.physics.sampling import _sample_cost_map_at_xy_yaw
from path_meanflow.config import MAP_CONFIG, SAFETY_COST_CONFIG, STABILITY_MAP_FILENAME

TARGET_SEMANTICS = "joint_curvature_stability_target_fit"
QUALITY_LIMITS = dict(position_rmse_m=.05, position_max_deviation_m=.15)
FREE = np.arange(2, 24)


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
    # Recheck the physical yaw-aware stability field.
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
        'stability_margin_min_m':float(margin.min()),
        'original_saved_point_stability_margin_min_m':float(original_margin.min()),
        'stability_ok':bool(float(margin.min())>=SAFETY_COST_CONFIG.d_safe_meters-eps),
        'boundary_ok':bool((np.abs(physical_position)<=MAP_CONFIG.half_extent-MAP_CONFIG.resolution+eps).all()),
        'seconds':time.monotonic()-started,'optimization_rounds':records}


@dataclass(frozen=True)
class RejectedTarget:
    index: int
    reasons: tuple


def collate_admitted_targets(items):
    rejected = [x for x in items if isinstance(x, RejectedTarget)]
    accepted = [x for x in items if not isinstance(x, RejectedTarget)]
    batch = default_collate(accepted) if accepted else {}
    batch['_target_admission'] = dict(attempted=len(items), used=len(accepted),
        rejected=len(rejected), reasons=dict(Counter(r for x in rejected for r in x.reasons)))
    return batch


@lru_cache(maxsize=1)
def fitting_matrices():
    return dict(fit=create_bspline_geometry_matrices(50, 26, 3),
                audit=create_bspline_geometry_matrices(10001, 26, 3))


def audit_controls(controls, path, map_data, cost_map, matrices):
    position, velocity, curvature = geometry(controls, matrices, 1.)
    _, extrema = cubic_curvature_extrema(controls, matrices[3])
    yaw = np.arctan2(velocity[:, 1], velocity[:, 0])
    margin = _sample_cost_map_at_xy_yaw(torch.tensor(position[None], dtype=torch.float32),
        torch.tensor(yaw[None], dtype=torch.float32), cost_map, MAP_CONFIG.cost_map_info(), 'cpu')[0].numpy()
    chord = np.linalg.norm(path[-1, :2]-path[0, :2])
    _, length = _polyline_sample(path[:, :2], np.linspace(0, 1, 50))
    reference, _ = _polyline_sample(path[:, :2], canonical_parameter_map(
        np.linspace(0, 1, len(position)), chord/length))
    deviation = np.linalg.norm(position-reference, axis=1)
    endpoint_yaw = np.arctan2(np.sin(yaw[[0, -1]]-path[[0, -1], 2]),
                              np.cos(yaw[[0, -1]]-path[[0, -1], 2]))
    known = np.asarray(map_data['valid_mask'], bool)
    ix = np.floor((position[:, 0]-map_data['bounds'][0])/map_data['resolution']).astype(int)
    iy = np.floor((position[:, 1]-map_data['bounds'][2])/map_data['resolution']).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < known.shape[1]) & (iy < known.shape[0])
    valid = np.zeros(len(position), bool)
    valid[inside] = known[iy[inside], ix[inside]]
    return dict(max_curvature=float(max(curvature.max(), extrema.max())),
        stability_margin_min_m=float(margin.min()),
        max_abs_position_m=float(np.abs(position).max()),
        endpoint_position_error_m=float(np.linalg.norm(position[[0, -1]]-path[[0, -1], :2], axis=1).max()),
        endpoint_yaw_error_rad=float(np.abs(endpoint_yaw).max()),
        minimum_geometric_speed=float(np.linalg.norm(velocity, axis=1).min()),
        original_map_valid_ok=bool(valid.all()),
        position_rmse_m=float(np.sqrt(np.mean(deviation**2))),
        position_max_deviation_m=float(deviation.max()))


def rejection_reasons(metrics, quality_limits=None):
    limits = QUALITY_LIMITS if quality_limits is None else quality_limits
    eps = SAFETY_COST_CONFIG.hard_constraint_epsilon
    if not all(np.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
        return ('nonfinite_target',)
    checks = {
        'curvature': max(metrics['max_curvature'], metrics['production_max_curvature']) <= SAFETY_COST_CONFIG.curvature_limit+eps,
        'stability': metrics['stability_margin_min_m'] >= SAFETY_COST_CONFIG.d_safe_meters-eps,
        'boundary': metrics['max_abs_position_m'] <= MAP_CONFIG.half_extent-MAP_CONFIG.resolution+eps,
        'endpoint_position': metrics['endpoint_position_error_m'] <= 1e-4,
        'endpoint_yaw': metrics['endpoint_yaw_error_rad'] <= 1e-4,
        'nondegenerate': metrics['minimum_geometric_speed'] >= SAFETY_COST_CONFIG.curvature_min_segment_meters*199-eps,
        'map_valid': metrics['original_map_valid_ok'],
    }
    checks.update({key: metrics[key] <= value for key, value in limits.items()})
    return tuple(key for key, passed in checks.items() if not passed)


def target_contract():
    return dict(semantic_version=TARGET_SEMANTICS, quality_limits=dict(QUALITY_LIMITS),
        curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
        stability_margin_min_m=SAFETY_COST_CONFIG.d_safe_meters,
        fit_frame='physical', model_target_frame='canonical', rejects='skip_no_resampling',
        stage1_loss='meanflow_only_no_physical_branch')


class ConstrainedTargetCache:
    def __init__(self, directory):
        # Each fitting rule keeps its own disk records, including rejections.
        self.directory = Path(directory) / TARGET_SEMANTICS
        self.memory = {}
        self.hits = 0
        self.fits = 0

    def get(self, path_file, path, map_data, cost_map, representation):
        source = Path(path_file)
        files = (source, source.with_name('map.p'), source.with_name(STABILITY_MAP_FILENAME))
        # File timestamps/sizes invalidate changed inputs without reading large maps again.
        stamp = dict(semantics=TARGET_SEMANTICS, source=str(source.resolve()),
            stability_map_filename=STABILITY_MAP_FILENAME,
            files=[(p.stat().st_mtime_ns, p.stat().st_size) for p in files],
            fit_config=dict(curvature=SAFETY_COST_CONFIG.curvature_limit,
                margin=SAFETY_COST_CONFIG.d_safe_meters,
                hab=[SAFETY_COST_CONFIG.stability_h_meters, SAFETY_COST_CONFIG.stability_a_meters,
                     SAFETY_COST_CONFIG.stability_b_meters],
                beta=representation.beta, dense_points=representation.dense_points))
        stamp = json.dumps(stamp, sort_keys=True)
        key = str(source.resolve())
        record = self.memory.get(key)
        destination = self.directory/source.parent.name/(source.stem+'.npz')
        if record is None and destination.exists():
            with np.load(destination, allow_pickle=False) as saved:
                record = dict(stamp=str(saved['stamp'].item()), state=saved['state'].copy(),
                    metrics=json.loads(str(saved['metrics'].item())))
        if record is not None and record['stamp'] == stamp:
            self.hits += 1
        else:
            captured = {}
            with torch.enable_grad():
                diagnostics = fit_constrained_path(path, source.parent, representation,
                    fitting_matrices(), SAFETY_COST_CONFIG.curvature_limit,
                    visualization=captured, cost_map=cost_map)
            state = torch.from_numpy(captured['candidate_state'])
            start, goal = torch.from_numpy(path[0, :3]), torch.from_numpy(path[-1, :3])
            canonical_path = canonicalize_trajectory(torch.from_numpy(path[:, :3]), start, goal)
            cs, cg = canonical_path[0], canonical_path[-1]
            with torch.no_grad():
                controls_c = representation.decode_control_points(state, cs, cg)[0]
                controls_p = decanonicalize_trajectory(controls_c.double(), start.double(), goal.double())
                audit = float(representation.audit_curvature(state, cs, cg).max())
            metrics = audit_controls(controls_p.double().numpy(), path, map_data, cost_map, fitting_matrices()['audit'])
            metrics.update(production_max_curvature=audit, fitting_seconds=diagnostics['seconds'],
                optimization_rounds=diagnostics['optimization_rounds'])
            record = dict(stamp=stamp, state=state.numpy(), metrics=metrics)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.npz', delete=False) as f:
                temporary = f.name
                np.savez_compressed(f, stamp=stamp, state=record['state'], metrics=json.dumps(metrics))
            os.replace(temporary, destination)
            self.fits += 1
        self.memory[key] = record
        return torch.from_numpy(record['state'].copy()), record['metrics']
