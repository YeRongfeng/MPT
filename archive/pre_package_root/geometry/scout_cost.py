"""Differentiable Scout endpoint costs against retained 3-D point clouds.

Collision/support predicates use ScoutGenerationAudit's primitives and plane;
visibility and regular-curve checks additionally constrain generated outputs.
They are sampled point-cloud checks, not watertight-mesh or execution safety.
"""
from functools import lru_cache
import itertools
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from geometry.scout import SCOUT_GEOMETRY, support_margin_torch
from geometry.scout_generation import CONTRACT, ScoutGenerationAudit
from geometry.scout_training import scout_map_known_mask, scout_stage1_training_contract
from geometry.scout_training import scout_mask_radius_meters
from grad_optimizer import (
    _sample_mask, build_signed_mask_distance_map, stable_analytic_curvature_violation,
    stable_analytic_yaw, top_tail_mean,
)
from map_config import CANONICAL_MAP_CONFIG


SCOUT_COST_SEMANTICS = 'scout_endpoint_true_support_slope_3d_points_fixed_controls_v1'


def scout_cost_contract():
    return {
        'semantic_version': SCOUT_COST_SEMANTICS,
        'stage1_data_contract': scout_stage1_training_contract(),
        'hard_generation_contract': dict(CONTRACT),
        'geometry_audit_points': 1001,
        'physics_cost_migrated': True,
        'spatial_audit_spacing_m': .05, 'yaw_audit_step_deg': 2.,
        'collision_soft_margin_m': .02,
        'collision_surrogate': 'max_product_of_expanded_primitive_penetrations',
        'support_normalization_m': SCOUT_GEOMETRY.contact_center_half_x_m,
        'weights_F_S_K': [1., 1., 1.], 'tail_fraction': .05,
        'mgda': 'raw_violating_nonzero_gradient_objectives_only',
        'short_segment_surrogate_m': .001,
        'regular_curve_speed_epsilon': 1e-8,
        'endpoint_yaw_tolerance_rad': CONTRACT['endpoint_yaw_tolerance_rad'],
        'execution_safety_verified': False,
    }


def densify_poses(xy, yaw):
    """Differentiable piecewise-linear densification of analytic samples."""
    dyaw = torch.atan2(torch.sin(yaw[1:]-yaw[:-1]), torch.cos(yaw[1:]-yaw[:-1]))
    counts = torch.maximum(torch.ceil(torch.linalg.vector_norm(xy[1:]-xy[:-1], dim=-1)/.05),
                           torch.ceil(dyaw.abs()/np.deg2rad(2))).clamp_min(1).detach().long()
    ids = torch.repeat_interleave(torch.arange(len(counts), device=xy.device), counts)
    offsets = torch.cumsum(counts, 0)-counts
    fraction = (torch.arange(len(ids), device=xy.device)-torch.repeat_interleave(offsets, counts))/counts[ids]
    positions = xy[ids]+fraction[:, None]*(xy[ids+1]-xy[ids])
    angles = yaw[ids]+fraction*dyaw[ids]
    return torch.cat([positions, xy[-1:]]), torch.cat([angles, yaw[-1:]])


class ScoutPhysicalWorld:
    def __init__(self, grid, points):
        self.audit = ScoutGenerationAudit(grid, points)
        self.fields = np.concatenate([self.audit.elevation[..., None], self.audit.normals], -1)
        self.unknown_prefix = np.pad((~self.audit.known).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        self.map_info = {'origin': (self.audit.bounds[0], self.audit.bounds[2], 0.),
                         'resolution': self.audit.resolution,
                         'size': (self.audit.known.shape[1], self.audit.known.shape[0], 1)}
        self.known_distance = build_signed_mask_distance_map(self.audit.known, self.map_info)

    def sample(self, xy):
        xmin, xmax, ymin, ymax = self.audit.bounds
        grid = torch.stack([2*(xy[:, 0]-xmin)/(xmax-xmin)-1,
                            2*(xy[:, 1]-ymin)/(ymax-ymin)-1], -1)[None, :, None]
        field = torch.as_tensor(self.fields, dtype=xy.dtype, device=xy.device).permute(2, 0, 1)[None]
        values = F.grid_sample(field, grid, align_corners=False, padding_mode='border')[0, :, :, 0].T
        normal = values[:, 1:]
        norm = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
        normal = torch.where(norm > 1e-9, normal/norm.clamp_min(1e-9), normal.new_tensor([0., 0., 1.]))
        return values[:, 0], normal

    def features(self, xy, yaw):
        """All poses at once; KD-tree selection is local and stop-gradient."""
        elevation, normal = self.sample(xy)
        nz = normal[:, 2].clamp_min(1e-6)
        c, s = torch.cos(yaw), torch.sin(yaw)
        forward = torch.stack([c, s, -(normal[:, 0]*c+normal[:, 1]*s)/nz], -1)
        forward = forward/torch.linalg.vector_norm(forward, dim=-1, keepdim=True)
        rotation = torch.stack([forward, torch.linalg.cross(normal, forward, dim=-1), normal], -1)
        origin = torch.cat([xy, (elevation+self.audit.base_height/nz)[:, None]], -1)
        ids = self.audit.tree.query_ball_point(origin.detach().cpu().numpy(), self.audit.cloud_radius)
        width = max(1, max(map(len, ids)))
        gathered = np.zeros((len(xy), width, 3), dtype=np.float64)
        valid = np.zeros((len(xy), width), dtype=bool)
        for index, neighbors in enumerate(ids):
            gathered[index, :len(neighbors)] = self.audit.points[neighbors]
            valid[index, :len(neighbors)] = True
        valid = torch.as_tensor(valid, device=xy.device)
        points = torch.as_tensor(gathered, dtype=xy.dtype, device=xy.device)
        local = torch.einsum('nki,nij->nkj', points-origin[:, None], rotation)
        collision = torch.zeros(len(xy), dtype=torch.bool, device=xy.device)
        coverage = torch.ones_like(collision)
        collision_penalty = xy.sum(-1)*0.
        clearance = xy.new_full((len(xy),), self.audit.cloud_radius)
        prefix = torch.as_tensor(self.unknown_prefix, device=xy.device)
        xmin, xmax, ymin, ymax = self.audit.bounds
        height, map_width = self.audit.known.shape
        padding = CONTRACT['collision_point_padding_m']
        soft_padding = padding+.02
        for volume in self.audit.volumes:
            transform = torch.as_tensor(volume['base_from_collision'], dtype=xy.dtype, device=xy.device)
            q = (local-transform[:3, 3]) @ transform[:3, :3]
            if volume['type'] == 'box':
                half = xy.new_tensor(volume['size_m'])/2
                signed = (q.abs()-half).amax(-1)-padding
                penetration = ((half+soft_padding-q.abs()).clamp_min(0)/(half+soft_padding)).prod(-1)
            elif volume['type'] == 'cylinder':
                radius, half_height = volume['radius_m'], volume['length_m']/2
                half = xy.new_tensor([radius, radius, half_height])
                radial = torch.linalg.vector_norm(q[..., :2], dim=-1)
                signed = torch.maximum(radial-radius, q[..., 2].abs()-half_height)-padding
                penetration = ((radius+soft_padding-radial).clamp_min(0)/(radius+soft_padding)
                               *(half_height+soft_padding-q[..., 2].abs()).clamp_min(0)/(half_height+soft_padding))
            else:
                radius = volume['radius_m']
                half = xy.new_full((3,), radius)
                distance = torch.linalg.vector_norm(q, dim=-1)
                signed = distance-radius-padding
                penetration = (radius+soft_padding-distance).clamp_min(0)/(radius+soft_padding)
            eligible = valid
            if 'wheel_link' in volume['link']:
                eligible = eligible & (local[..., 2]+self.audit.base_height > CONTRACT['wheel_support_band_m'])
            collision |= ((signed <= 0) & eligible).any(-1)
            clearance = torch.minimum(clearance, torch.where(eligible, signed, self.audit.cloud_radius).amin(-1))
            collision_penalty = torch.maximum(collision_penalty, torch.where(eligible, penetration, 0.).amax(-1))
            corners = xy.new_tensor(list(itertools.product((-1., 1.), repeat=3)))*half
            corners = corners @ transform[:3, :3].T+transform[:3, 3]
            world_corners = torch.einsum('ki,nji->nkj', corners, rotation)+origin[:, None]
            lo, hi = world_corners[..., :2].amin(1), world_corners[..., :2].amax(1)
            inside = (lo[:, 0] >= xmin) & (hi[:, 0] < xmax) & (lo[:, 1] >= ymin) & (hi[:, 1] < ymax)
            origin_xy = xy.new_tensor([xmin, ymin])
            low = torch.floor((lo-origin_xy)/self.audit.resolution).long()
            high = torch.floor((hi-origin_xy)/self.audit.resolution).long()
            x0, y0 = low[:, 0].clamp(0, map_width-1), low[:, 1].clamp(0, height-1)
            x1, y1 = high[:, 0].clamp(0, map_width-1)+1, high[:, 1].clamp(0, height-1)+1
            unknown = prefix[y1, x1]-prefix[y0, x1]-prefix[y1, x0]+prefix[y0, x0]
            coverage &= inside & (unknown == 0)
        margin = torch.nan_to_num(support_margin_torch(normal, yaw), neginf=-SCOUT_GEOMETRY.contact_center_half_x_m)
        slope_deg = torch.rad2deg(torch.atan2(torch.linalg.vector_norm(normal[:, :2], dim=-1), normal[:, 2]))
        known_clearance = _sample_mask(xy[None], self.known_distance.to(device=xy.device, dtype=xy.dtype), self.map_info)[0]
        box_clearance = torch.stack([xy[:, 0]-xmin, xmax-xy[:, 0], xy[:, 1]-ymin, ymax-xy[:, 1]], -1).amin(-1)
        visibility_clearance = torch.minimum(known_clearance, box_clearance)-scout_mask_radius_meters()
        return {'support_margin': margin, 'slope_deg': slope_deg, 'collision_ok': ~collision,
                'coverage_ok': coverage, 'collision_penalty': collision_penalty,
                'collision_clearance': clearance, 'visibility_clearance': visibility_clearance}


@lru_cache(maxsize=8)
def load_scout_world(directory):
    directory = Path(directory)
    with (directory/'map.p').open('rb') as handle:
        data = pickle.load(handle)
    scout_map_known_mask(data)
    tensor = np.asarray(data['tensor'])
    grid = {key: tensor[..., i] for i, key in enumerate(('elevation', 'normal_x', 'normal_y', 'normal_z'))}
    grid.update({key: data[key] for key in ('bounds', 'resolution', 'observed_mask', 'valid_mask')})
    with np.load(directory/data['collision_points_file']) as cloud:
        return ScoutPhysicalWorld(grid, cloud['points'])


def scout_endpoint_cost(physical, canonical, worlds, mask, signed_mask, start, goal):
    """Return per-path F/S/K losses and sampled hard predicates."""
    yaw, yaw_scale = stable_analytic_yaw(physical['first_derivative'], num_trajectory_points=physical['position'].shape[1])
    raw_turning, speed = stable_analytic_curvature_violation(
        physical['first_derivative'], physical['second_derivative'], curvature_limit=1.6,
        num_trajectory_points=physical['position'].shape[1])
    rows, checks = [], []
    for index, world in enumerate(worlds):
        xy, angles = densify_poses(physical['position'][index], yaw[index])
        features = world.features(xy, angles)
        # Task canonicalization is a rigid transform of physical XY.
        from geometry.canonicalization import canonicalize_trajectory
        canonical_xy = canonicalize_trajectory(xy, start[index], goal[index])
        distance = _sample_mask(canonical_xy[None], signed_mask[index:index+1],
                                CANONICAL_MAP_CONFIG.cost_map_info())[0]
        visible = _sample_mask(canonical_xy[None], mask[index:index+1],
                               CANONICAL_MAP_CONFIG.cost_map_info(), mode='nearest')[0] > .5
        bounds = CANONICAL_MAP_CONFIG.bounds
        box = torch.stack([canonical_xy[:, 0]-bounds[0], bounds[1]-canonical_xy[:, 0],
                           canonical_xy[:, 1]-bounds[2], bounds[3]-canonical_xy[:, 1]], -1).amin(-1)
        mask_violation = F.relu(-torch.minimum(torch.minimum(distance, box), features['visibility_clearance']))/CANONICAL_MAP_CONFIG.resolution
        support_violation = F.relu(-features['support_margin'])/SCOUT_GEOMETRY.contact_center_half_x_m
        slope_violation = F.relu(features['slope_deg']/CONTRACT['slope_cap_deg']-1.)
        support = top_tail_mean((support_violation+slope_violation)[None], .05)[0]
        forbidden = top_tail_mean((mask_violation+features['collision_penalty'])[None], .05)[0]
        short = F.relu(1e-3*(physical['position'].shape[1]-1)-speed[index])
        curvature = top_tail_mean((torch.log1p(raw_turning[index])+short)[None], .05)[0]
        finite = torch.isfinite(xy).all() & torch.isfinite(angles).all()
        support_ok = (features['support_margin'] > 0).all()
        slope_ok = (features['slope_deg'] <= CONTRACT['slope_cap_deg']+1e-6).all()
        collision_ok = features['collision_ok'].all()
        coverage_ok = features['coverage_ok'].all()
        mask_ok = visible.all() & (distance >= 0).all() & (box >= 0).all()
        curvature_ok = (physical['curvature'][index] <= 1.6+1e-6).all() & (speed[index] > 1e-8).all()
        yaw_errors = torch.atan2(torch.sin(yaw[index, [0, -1]]-torch.stack([start[index, 2], goal[index, 2]])),
                                 torch.cos(yaw[index, [0, -1]]-torch.stack([start[index, 2], goal[index, 2]]))).abs()
        endpoint_ok = (yaw_errors <= CONTRACT['endpoint_yaw_tolerance_rad']).all()
        stability_ok = support_ok & slope_ok
        forbidden_ok = collision_ok & coverage_ok & mask_ok
        violation = torch.maximum(mask_violation+features['collision_penalty'], support_violation+slope_violation)
        segment = torch.linalg.vector_norm(xy[1:]-xy[:-1], dim=-1)
        rows.append({'forbidden_region': forbidden, 'stability': support, 'curvature': curvature,
                     'collision': features['collision_penalty'].max(),
                     'support': support_violation.max(), 'slope': slope_violation.max(),
                     'min_stability_margin': features['support_margin'].min(),
                     'curvature_max': physical['curvature'][index].max(),
                     'analytic_speed_min': speed[index].min(),
                     'analytic_yaw_backward_scale_min': yaw_scale[index].min(),
                     'raw_turning_violation_max': raw_turning[index].max()})
        checks.append({'strict_valid': finite & stability_ok & forbidden_ok & curvature_ok & endpoint_ok,
                       'forbidden_region_ok': forbidden_ok, 'stability_ok': stability_ok,
                       'curvature_ok': curvature_ok, 'endpoint_yaw_ok': endpoint_ok,
                       'collision_ok': collision_ok, 'support_ok': support_ok, 'slope_ok': slope_ok,
                       'map_coverage_ok': coverage_ok, 'mask_ok': mask_ok,
                       'violation_max_normalized': torch.maximum(violation.max(), raw_turning[index].max()),
                       'violation_integral_normalized_m': ((violation[1:]+violation[:-1])*.5*segment).sum()
                            +torch.log1p(raw_turning[index]).mean()*segment.sum()})
    components = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
    for key in ('forbidden_region', 'stability', 'curvature'):
        components['weighted_'+key] = components[key]
    components['task_cost'] = sum(components[key] for key in ('forbidden_region', 'stability', 'curvature'))
    validity = {key: torch.stack([row[key] for row in checks]) for key in checks[0]}
    return components, validity
