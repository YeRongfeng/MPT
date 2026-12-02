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
from torch.utils.data import default_collate

from boundary_constrained_path import _polyline_sample, canonical_parameter_map
from bspline_utils import create_bspline_geometry_matrices, cubic_curvature_extrema
from geometry.canonicalization import canonicalize_trajectory, decanonicalize_trajectory
from geometry.constrained_fit import fit_constrained_path, geometry
from grad_optimizer import _sample_cost_map_at_xy_yaw
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG, STABILITY_MAP_FILENAME


SAMPLED_TARGET_SEMANTICS = 'lazy_joint_curvature_stability_fit_float32_canonical_audit10001_v1'
CURVATURE_TRIGGERED_TARGET_SEMANTICS = 'lazy_joint_curvature_stability_fit_cubic_extrema_v2'
TARGET_SEMANTICS = 'lazy_joint_curvature_stability_fit_either_violation_v3'
CONSTRAINED_TARGET_VERSIONS = (SAMPLED_TARGET_SEMANTICS, CURVATURE_TRIGGERED_TARGET_SEMANTICS, TARGET_SEMANTICS)
QUALITY_LIMITS = dict(position_rmse_m=.05, position_max_deviation_m=.15)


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
