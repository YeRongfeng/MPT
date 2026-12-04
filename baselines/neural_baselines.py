"""Controlled forest baselines on the Path MeanFlow spline backbone."""

from functools import lru_cache
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from path_meanflow.config import CANONICAL_MAP_CONFIG as GRID, SAFETY_COST_CONFIG as SAFETY
from path_meanflow.geometry.canonical import decanonicalize_trajectory
from path_meanflow.inference.planner import _prepare_inputs, load_inference_model
from path_meanflow.inference.visible_gate import _select, score_visible_candidates
from path_meanflow.models.transformer import PathMeanFlowTransformer
from path_meanflow.physics.sampling import build_signed_mask_distance_map

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
METHODS = {
    "det_spline_reg": ("det_spline_reg", "det_spline_reg_s2.pth", 1),
    "cfm_ode_nfe1": ("cfm_ode", "cfm_ode_forest_pcseg.pth", 1),
    "cfm_ode_nfe20": ("cfm_ode", "cfm_ode_forest_pcseg.pth", 20),
    "spline_ddim_guidance": ("spline_ddim_guidance", "spline_ddim_forest_pcseg.pth", 20),
}
DDPM_STEPS = 1000


class DeterministicSplineRegressor(PathMeanFlowTransformer):
    """Use the same deterministic source through the shared Stage 2 entry point."""

    def sample_one_step(self, map_input, start_pose, goal_pose, source_noise=None, return_state=False):
        zero = map_input.new_zeros(len(map_input), self.num_edges, 2)
        return super().sample_one_step(map_input, start_pose, goal_pose, zero, return_state)


def cosine_alpha_bar(device):
    """Cumulative DDPM alphas, indexed from the clean state at step zero."""
    time = torch.arange(DDPM_STEPS + 1, device=device, dtype=torch.float64) / DDPM_STEPS
    cosine = ((time + 0.008) / 1.008 * (torch.pi / 2)).cos().square()
    beta = (1 - cosine[1:] / cosine[:-1]).clamp(max=0.999)
    return torch.cat((beta.new_ones(1), (1 - beta).cumprod(0))).float()


class CachedCondition:
    """Cache time-independent raster and pose encoding across steps and draws."""

    def __init__(self, model, image, start, goal):
        self.model = model
        features = model.map_fe_block2(model.map_fe_block1(image))
        deep = model.map_fe_block4(model.map_fe_block3(features))
        self.map_tokens = model.map_position_enc(model.reorder_dims(deep), conv_shape=deep.shape[-2:])
        self.start, self.goal = start, goal
        self.pose_embeddings = (model.pose_embedder(start), model.pose_embedder(goal))
        self.location = 0
        if model.location_conditioner is not None:
            self.location, _ = model.location_conditioner(
                features, start, goal, model.guidance_encoder.n_path_steps, raw_map=image,
            )

    def __call__(self, state, t, r):
        model = self.model
        time = self.start.new_full((len(self.start),), t)
        time_emb = model.time_embedder(time)
        interval_emb = model.time_embedder(torch.full_like(time, t - r))
        condition = model.cond_mlp(torch.cat((time_emb, interval_emb, *self.pose_embeddings), dim=-1))
        guide = model.guidance_encoder(
            self.map_tokens, self.start, self.goal, time_emb, interval_emb,
        ) + self.location
        # In batch validation there is one source per task. In planning there
        # is one task and its guide/condition broadcast across all sources.
        guide = guide.expand(len(state), -1, -1)
        condition = condition.expand(len(state), -1)
        path = model.path_patchify(state) + model.path_pos_embed
        path = model.dropout(model.layer_norm(path))
        for block in model.dit_blocks:
            path = block(path, guide, condition)
        return model.main_pred(model.layer_norm(path))


class VisibleSplineCost:
    """Differentiable configuration clearance and support from the visible raster."""

    def __init__(self, image):
        mask = image[:, 3:4] > 0.5
        normals = torch.where(mask, image[:, :3], 0.0)
        self.field = torch.cat((
            build_signed_mask_distance_map(mask[:, 0], GRID.cost_map_info())[:, None],
            mask.to(image.dtype),
            normals,
        ), dim=1)

    def __call__(self, geometry, curvature):
        xy = geometry["position"]
        thirds = torch.cat((
            xy,
            xy[:, :-1].lerp(xy[:, 1:], 1 / 3),
            xy[:, :-1].lerp(xy[:, 1:], 2 / 3),
        ), dim=1)
        cell = (thirds + GRID.half_extent) / GRID.resolution - 0.5
        grid = (cell / (GRID.grid_size - 1) * 2 - 1).unsqueeze(0)
        sampled = F.grid_sample(self.field, grid, padding_mode="border", align_corners=True)[0]
        # Border sampling gives the interior field gradient and the box term
        # supplies the restoring gradient beyond the canonical raster.
        clearance = torch.minimum(sampled[0], (GRID.half_extent - thirds.abs()).amin(-1))
        forbidden = F.relu(0.5 * GRID.resolution - clearance).mean(1) / GRID.resolution

        observed = sampled[1, :, :xy.shape[1]]
        normals = sampled[2:, :, :xy.shape[1]] / observed.clamp_min(1e-6)
        nx, ny, nz = normals.unbind(0)
        # Algebraic form of the Visible Gate's gravity-shift calculation.
        # XY signs follow the checkpoint raster. Flat normals give zero shift.
        yaw = geometry["yaw"]
        sign = torch.where(nz < 0, -1.0, 1.0)
        nx, ny = -sign * nx, -sign * ny
        vertical = nz.abs().clamp_min(1e-4)
        length = torch.linalg.vector_norm(normals, dim=0).clamp_min(1e-4)
        forward = nx * yaw.cos() + ny * yaw.sin()
        lateral = (nx * yaw.sin() - ny * yaw.cos()) * (vertical / length)
        horizontal = torch.linalg.vector_norm(torch.stack((nx, ny)), dim=0)
        denominator = torch.linalg.vector_norm(torch.stack((forward, lateral)), dim=0).clamp_min(1e-6)
        shift = SAFETY.stability_h_meters * horizontal / (vertical * denominator)
        forward_excess = F.relu((shift * forward).abs() / SAFETY.stability_b_meters - 1)
        lateral_excess = F.relu((shift * lateral).abs() / SAFETY.stability_a_meters - 1)
        support = torch.where(observed > 0.5, torch.log1p(forward_excess + lateral_excess), 0.0).mean(1)

        excess = F.relu(curvature / SAFETY.curvature_limit - 1)
        bend = torch.log1p(excess).topk(11, dim=1).values.mean(1)
        return forbidden + support + bend


@torch.no_grad()
def sample_states(model, image, start, goal, source, *, family, nfe, guidance=None, eta=0.0):
    if family == "det_spline_reg":
        ones = source.new_ones(len(source))
        return model(image, torch.zeros_like(source), ones, torch.zeros_like(ones), start, goal)

    predict = CachedCondition(model, image, start, goal)
    state = source
    if family == "cfm_ode":
        for step in range(nfe, 0, -1):
            t = step / nfe
            state = state - predict(state, t, t) / nfe
        return state

    alpha = cosine_alpha_bar(source.device)
    stride = DDPM_STEPS // nfe
    # Leading DDIM grid, offset by one since alpha[0] is the clean state.
    for step in range(DDPM_STEPS - stride + 1, 0, -stride):
        previous = max(0, step - stride)
        t = step / DDPM_STEPS
        noise = predict(state, t, t)
        clean = (state - (1 - alpha[step]).sqrt() * noise) / alpha[step].sqrt()
        if eta:
            with torch.enable_grad():
                proposal = clean.detach().requires_grad_(True)
                poses = (start.expand(len(source), -1), goal.expand(len(source), -1))
                geometry = model.evaluate_trajectory_state(proposal, *poses)
                curvature = model.audit_trajectory_state_curvature(proposal, *poses)
                gradient, = torch.autograd.grad(guidance(geometry, curvature).sum(), proposal)
            # Limit each draw's step in the whitened metric. The denoiser is
            # frozen and the derivative is with respect to the predicted x0.
            norm = torch.linalg.vector_norm(gradient.flatten(1), dim=1)
            clean = clean - eta * gradient / norm.clamp_min(1)[:, None, None]
        state = alpha[previous].sqrt() * clean + (1 - alpha[previous]).sqrt() * noise
    return state


@lru_cache(maxsize=2)
def _load_model(checkpoint, device):
    return load_inference_model(checkpoint, device)


@torch.no_grad()
def plan_neural_baseline(task, *, method, source_seed, device=None, checkpoint=None, count=1, eta=None,
                         prepare_inputs=None):
    family, name, nfe = METHODS[method]
    if count not in (1, 16) or (family == "det_spline_reg" and count != 1):
        raise ValueError("Expected K=1 or K=16 for generative methods, K=1 for deterministic regression")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, metadata = _load_model(str(checkpoint or CHECKPOINT_DIR / name), device)
    if metadata.get("baseline_family") != family:
        raise ValueError(f"Expected {family} weights")
    if family == "spline_ddim_guidance" and (eta is None or not isfinite(eta) or eta < 0):
        raise ValueError("DDIM evaluation requires a finite, nonnegative guidance step")
    guided = family == "spline_ddim_guidance" and eta > 0

    started = perf_counter()
    seed = int(source_seed) + int(task.path_id) * 1_000_003
    result = dict(input="canonical_visible_normals", nfe=nfe, num_candidates=count)
    try:
        if prepare_inputs is None:
            image, start, goal, world_start, world_goal, _ = _prepare_inputs(
                model, metadata, device, task.visible_normals, task.mask, task.start, task.goal,
                seed, visible_only=True,
            )
        else:
            seed = int(source_seed)
            image, start, goal, world_start, world_goal = prepare_inputs(model, metadata, device)
    except ValueError as exc:
        if "lies in unknown or forbidden vehicle-center space" not in str(exc):
            raise
        return dict(result, found=False, path=None, expansions=0, failure_reason="occupied_endpoint",
                    setup_time_ms=(perf_counter() - started) * 1000, query_time_ms=0.0)
    guidance = VisibleSplineCost(image) if guided else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    setup_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    if family == "det_spline_reg":
        source = image.new_zeros(1, model.num_edges, 2)
    else:
        generator = torch.Generator().manual_seed(seed)
        # Draw separately so K=1 matches candidate zero of K=16 on both devices.
        source = torch.stack([torch.randn(model.num_edges, 2, generator=generator) for _ in range(count)]).to(device)
    state = sample_states(
        model, image, start, goal, source, family=family, nfe=nfe, guidance=guidance,
        eta=eta if guided else 0.0,
    )
    poses = (start.expand(count, -1), goal.expand(count, -1))
    geometry = model.evaluate_trajectory_state(state, *poses)
    audit = model.audit_trajectory_state_curvature(state, *poses)
    finite = (state.isfinite().flatten(1).all(1) & geometry["position"].isfinite().flatten(1).all(1)
              & geometry["yaw"].isfinite().all(1) & audit.isfinite().all(1))
    index, found, gate_passed = 0, bool(finite[0]), None
    reason = None if found else "nonfinite_path"
    if count > 1:
        scores = score_visible_candidates(image, geometry, audit)
        scores["gate_all_ok"] = scores["gate_all_ok"] & finite
        selection, passed = _select(scores)
        index, found = int(selection), bool(passed)
        gate_passed = int(scores["gate_all_ok"].sum())
        reason = None if found else "visible_gate_rejected"
    path = None
    if found:
        pose = torch.cat((geometry["position"][index], geometry["yaw"][index, :, None]), dim=-1)
        path = decanonicalize_trajectory(pose, world_start, world_goal).cpu().numpy()
        result.update(endpoint_tangent_yaw=path[[0, -1], 2],
                      curvature=geometry["curvature"][index].cpu().numpy(),
                      curvature_audit=audit[index].cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(result, found=found, path=path, expansions=count, failure_reason=reason,
                gate_passed_count=gate_passed, setup_time_ms=setup_ms,
                query_time_ms=(perf_counter() - started) * 1000)
