"""One observed forest raster, one conditional encoding, K one-step spline proposals."""
import torch
import torch.nn.functional as F

from path_meanflow.config import CANONICAL_MAP_CONFIG as GRID, SAFETY_COST_CONFIG as SAFETY


@torch.inference_mode()
def sample_batch_candidates(model, map_input, start_cond, goal_cond, source_noise):
    """Clean ep20 architecture. Poses are (1,4) normalized, returned positions in metres."""
    if model.training or model.terrain_decoder is not None:
        raise ValueError("Shared-condition sampling requires the clean eval-mode route model")
    if map_input.shape != (1, 4, *GRID.map_shape) or start_cond.shape != (1, 4) or goal_cond.shape != (1, 4):
        raise ValueError("Expected one canonical four-channel raster and one normalized pose pair")
    if source_noise.ndim != 3 or source_noise.shape[1:] != (model.num_edges, 2) or len(source_noise) == 0:
        raise ValueError("Expected K source draws of shape (num_edges, 2)")
    # Same modules as PathDiffusionTransformer.forward at t=1,r=0. Both time
    # embeddings have the same input. Only the path tokens depend on the draw.
    count = len(source_noise)
    features = model.map_fe_block2(model.map_fe_block1(map_input))
    deep = model.map_fe_block4(model.map_fe_block3(features))
    tokens = model.map_position_enc(model.reorder_dims(deep), conv_shape=deep.shape[-2:])
    time = model.time_embedder(map_input.new_ones(1))
    cond = model.cond_mlp(torch.cat((time, time, model.pose_embedder(start_cond),
                                     model.pose_embedder(goal_cond)), dim=-1))
    guide = model.guidance_encoder(map_tokens=tokens, start_pose=start_cond, goal_pose=goal_cond,
                                   t_emb=time, h_emb=time)
    if model.location_conditioner is not None:
        location, _ = model.location_conditioner(features, start_cond, goal_cond, guide.size(1), raw_map=map_input)
        guide = guide + location
    guide = guide.expand(count, -1, -1)
    cond = cond.expand(count, -1)
    path = model.path_patchify(model.validate_path_coordinates(source_noise)) + model.path_pos_embed
    path = model.dropout(model.layer_norm(path))
    for block in model.dit_blocks:
        path = block(path, guide, cond)
    prediction = model.validate_path_coordinates(model.main_pred(model.layer_norm(path)))
    state = model.validate_path_coordinates(prediction)
    start, goal = start_cond.expand(count, -1), goal_cond.expand(count, -1)
    return model.evaluate_trajectory_state(state, start, goal), model.audit_trajectory_state_curvature(state, start, goal)


def _support_margin(normals, yaw):
    """Signed metres to the nearest vehicle support edge at continuous yaw.

    compute_map_yaw_bins uses saved forest XY signs and orients normals upward.
    The reference stores binary interiors. Its ESDF has different magnitudes.
    """
    nx, ny, nz = normals.unbind(-1)
    length = torch.linalg.vector_norm(normals, dim=-1)
    valid = torch.isfinite(length) & (length > 1e-6) & (nz.abs() > 1e-6)
    sign = torch.where(nz < 0, -1., 1.)
    nx, ny, nz = -sign * nx, -sign * ny, nz.abs()
    shift = SAFETY.stability_h_meters * torch.hypot(nx, ny) / nz.clamp_min(1e-12)
    delta = yaw - torch.atan2(ny, nx)
    beta = torch.atan2((nz / length.clamp_min(1e-12)) * delta.sin(), delta.cos())
    margin = torch.minimum(SAFETY.stability_b_meters - (shift * beta.cos()).abs(),
                           SAFETY.stability_a_meters - (shift * beta.sin()).abs())
    return torch.where(valid, margin, -SAFETY.stability_h_meters)


@torch.inference_mode()
def score_visible_candidates(map_input, geometry, curvature_1001, *, curvature_limit=1.6):
    """Check visibility at vertices and segment thirds, and stability at vertices."""
    if map_input.shape != (1, 4, *GRID.map_shape):
        raise ValueError("Expected a single canonical observed map")
    xy, yaw = geometry['position'], geometry['yaw']
    if xy.shape != (*yaw.shape, 2) or yaw.ndim != 2 or curvature_1001.shape != (len(xy), 1001):
        raise ValueError("Expected batched XY, yaw and 1001 analytic curvature samples")
    half = GRID.half_extent
    in_bounds = ((xy >= -half) & (xy < half)).all(-1)
    cell = (xy + half) / GRID.resolution - .5
    grid = (cell / (GRID.grid_size - 1) * 2 - 1).unsqueeze(0)
    sampled = F.grid_sample(map_input, grid, mode='nearest', padding_mode='border', align_corners=True)[0]
    visible = in_bounds & (sampled[3] > .5)
    inner_xy = torch.cat((xy[:, :-1].lerp(xy[:, 1:], 1 / 3),
                          xy[:, :-1].lerp(xy[:, 1:], 2 / 3)), dim=1)
    inner_bounds = ((inner_xy >= -half) & (inner_xy < half)).all(-1)
    inner_cell = (inner_xy + half) / GRID.resolution - .5
    inner_grid = (inner_cell / (GRID.grid_size - 1) * 2 - 1).unsqueeze(0)
    inner_mask = F.grid_sample(map_input[:, 3:4], inner_grid, mode='nearest',
                               padding_mode='border', align_corners=True)[0, 0]
    inner_visible = inner_bounds & (inner_mask > .5)
    missing = (~visible).sum(1) + (~inner_visible).sum(1)
    mask_ok = missing == 0
    # Mask before arithmetic, including when hidden bytes contain NaNs.
    normals = torch.where(visible[..., None], sampled[:3].permute(1, 2, 0), 0.)
    margin = _support_margin(normals, yaw)
    visible_count = visible.sum(1)
    minimum = margin.masked_fill(~visible, torch.inf).amin(1)
    minimum = torch.where(visible_count > 0, minimum, 0.)
    violation = torch.where(visible, (-margin).relu(), 0.)
    peak = curvature_1001.abs().amax(1)
    excess = (peak - curvature_limit).relu()
    curv_ok = excess <= SAFETY.hard_constraint_epsilon
    stab_ok = (visible_count > 0) & (minimum > 0)
    return dict(peak_curvature=peak, curv_excess=excess, curv_ok=curv_ok, mask_ok=mask_ok,
                mask_violation_count=missing, mask_violation_mean=missing.float() / (3 * xy.shape[1] - 2),
                visible_points=visible_count, vis_min_stability=minimum, vis_stab_ok=stab_ok,
                vis_stab_violation_max=violation.amax(1),
                vis_stab_violation_mean=violation.sum(1) / visible_count.clamp_min(1),
                gate_all_ok=curv_ok & mask_ok & stab_ok)


def _select(scores):
    """Lexicographic minima on device. Exact ties use the original draw order."""
    passes = scores['gate_all_ok']
    has_pass = passes.any()
    eligible = passes | ~has_pass
    criteria = (
        torch.where(has_pass, -scores['vis_min_stability'], (scores['mask_violation_count'] > 0).float()),
        torch.where(has_pass, scores['peak_curvature'], scores['mask_violation_mean']),
        torch.where(has_pass, 0., scores['vis_stab_violation_max']),
        torch.where(has_pass, 0., scores['curv_excess']),
    )
    for value in criteria:
        eligible = eligible & (value == value.masked_fill(~eligible, torch.inf).amin())
    return eligible.int().argmax(), has_pass


@torch.inference_mode()
def select_with_visible_gate(model, map_input, start_cond, goal_cond, source_noise, *, curvature_limit=1.6):
    """Return GPU scalar draw index, unbatched selected geometry, pass flag and diagnostics."""
    geometry, curvature = sample_batch_candidates(model, map_input, start_cond, goal_cond, source_noise)
    scores = score_visible_candidates(map_input, geometry, curvature, curvature_limit=curvature_limit)
    index, passed = _select(scores)
    selected = {key: value.index_select(0, index.reshape(1))[0] for key, value in geometry.items()}
    return index, selected, passed, scores
