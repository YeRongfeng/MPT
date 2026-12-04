"""Stage 1 path imitation with the adaptive conditional MeanFlow objective."""

import math

import torch
from torch.func import functional_call, jvp

from path_meanflow.config import SAFETY_COST_CONFIG
from path_meanflow.geometry.poses import normalize_poses


def stage1_endpoint_curvature_auxiliary(
    model,
    endpoint_state,
    start_condition,
    goal_condition,
    *,
    tail_ratio=0.01,
    curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
):
    """Robust hard-curvature surrogate on the deployed endpoint output."""
    tail_ratio = float(tail_ratio)
    if not 0.0 < tail_ratio <= 1.0:
        raise ValueError("tail_ratio must be in (0,1]")
    audit_curvature = model.audit_trajectory_state_curvature(
        endpoint_state,
        start_condition,
        goal_condition,
    )
    relative_excess = torch.relu(
        audit_curvature / float(curvature_limit) - 1.0
    )
    # Bounded barrier: preserve an O(1) slope near the hard boundary while
    # preventing highly curved random initial outputs from dominating Stage 1.
    robust_excess = relative_excess / (1.0 + relative_excess)
    tail_count = max(
        1,
        int(math.ceil(robust_excess.shape[1] * tail_ratio)),
    )
    penalty = torch.topk(
        robust_excess,
        k=tail_count,
        dim=1,
        largest=True,
        sorted=False,
    ).values.mean()
    pass_rate = (
        audit_curvature.amax(dim=1)
        <= float(curvature_limit)
        + float(SAFETY_COST_CONFIG.hard_constraint_epsilon)
    ).float().mean()
    return penalty, pass_rate, audit_curvature


def _sample_meanflow_interval(batch_size, device, generator):
    t1, t2 = (torch.randn(2, batch_size, device=device, generator=generator) - 0.4).sigmoid().clamp_min(0.05)
    kind = torch.rand(batch_size, device=device, generator=generator)
    endpoint = kind < 0.25
    anchor = (kind >= 0.25) & (kind < 0.5)
    lo, hi = torch.minimum(t1, t2), torch.maximum(t1, t2)
    # Clipping two draws to the floor can collapse an intended strict interval.
    tie = lo == hi
    hi = torch.where(tie, torch.nextafter(hi, torch.ones_like(hi)), hi)
    lo = torch.where(tie & (lo == 1), torch.nextafter(lo, torch.zeros_like(lo)), lo)
    t = torch.where(endpoint, 1., torch.where(anchor, t1, hi))
    r = torch.where(endpoint, 0., torch.where(anchor, t1, lo))
    return t, r


def meanflow_transport_loss(
    model,
    map_input,
    start_pose,
    goal_pose,
    source,
    target,
    device,
    *,
    endpoint_loss_weight=0.0,
    generator=None,
    endpoint_curvature_weight=0.05,
    endpoint_curvature_tail_ratio=0.01,
    curvature_limit=SAFETY_COST_CONFIG.curvature_limit,
    location_weight=0.1,
):
    """在给定地图和起终位姿下，对配对的先验与目标路径计算 MeanFlow 损失。

    t=1 为先验，t=0 为目标。网络输出自由路径坐标，再由它们计算平均速度 u。
    沿 source - target 方向得到的导数用于构造瞬时速度预测 V，与样本速度比较。
    另在 (r,t)=(0,1) 计算单步路径回归误差。曲率辅助项由传入的权重控制。
    """
    map_input = map_input.float().to(device)
    source = model.validate_path_coordinates(source.float().to(device))
    target = model.validate_path_coordinates(target.float().to(device))
    start, goal = normalize_poses(
        start_pose, goal_pose, model.coordinate_scale, device
    )
    batch_size = source.shape[0]
    t, r = _sample_meanflow_interval(batch_size, device, generator)
    t.requires_grad_(True)
    target_v = model.validate_path_coordinates(source - target)
    z_t = model.validate_path_coordinates(
        (1.0 - t[:, None, None]) * target + t[:, None, None] * source
    )

    # Endpoint training updates BN buffers before this eval-mode graph's
    # backward. Preserve the statistics used by its forward; otherwise BN's
    # backward silently reads the updated running variance.
    bn_buffers = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            for key, value in module.named_buffers(recurse=False):
                bn_buffers[f"{name}.{key}" if name else key] = value.clone()

    def average_velocity(z_arg, t_arg, r_arg):
        inputs = (map_input, z_arg, t_arg, r_arg, start, goal)
        if bn_buffers:
            output = functional_call(model, bn_buffers, inputs)
        else:
            output = model(*inputs)
        output = model.validate_path_coordinates(output)
        denominator = t_arg.clamp_min(0.05)
        return model.validate_path_coordinates((z_arg - output) / denominator[:, None, None])

    was_training = model.training
    # JVP 内禁用 dropout/BN 状态更新，但保留参数梯度。
    model.eval()
    try:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_mem_efficient=False,
            enable_math=True,
        ):
            velocity, derivative = jvp(
                average_velocity,
                (z_t, t, r),
                (target_v, torch.ones_like(t), torch.zeros_like(r)),
            )
    finally:
        model.train(was_training)

    derivative_limit = 10.0
    induced_velocity = model.validate_path_coordinates(
        velocity
        + (t - r)[:, None, None] * derivative.detach().clamp(-derivative_limit, derivative_limit)
    )
    squared_error = (induced_velocity - target_v).square()
    per_sample_mse = squared_error.mean(dim=(1, 2))
    adaptive_weight = (per_sample_mse.detach() + 1.0).pow(-0.75)
    flow_loss = (adaptive_weight * per_sample_mse).mean()

    one = torch.ones(batch_size, device=device)
    zero = torch.zeros(batch_size, device=device)
    if location_weight:
        endpoint_pred, features = model(map_input, source, one, zero, start, goal, return_features=True)
        expert_controls = model.decode_path_coordinates(target, start, goal)
        location_loss = model.location_conditioner.expert_loss(features["location_logits"], expert_controls)
    else:
        endpoint_pred = model(map_input, source, one, zero, start, goal)
        location_loss = endpoint_pred.new_zeros(())
    endpoint_loss = (
        model.validate_path_coordinates(endpoint_pred) - target
    ).square().mean()
    curvature_weight = float(endpoint_curvature_weight)
    if curvature_weight < 0.0:
        raise ValueError("endpoint_curvature_weight must be non-negative")
    tail_ratio = float(endpoint_curvature_tail_ratio)
    if not 0.0 < tail_ratio <= 1.0:
        raise ValueError("endpoint_curvature_tail_ratio must be in (0,1]")
    if curvature_weight > 0.0:
        (
            curvature_aux,
            curvature_pass_rate,
            _,
        ) = stage1_endpoint_curvature_auxiliary(
            model,
            endpoint_pred,
            start,
            goal,
            tail_ratio=tail_ratio,
            curvature_limit=curvature_limit,
        )
    else:
        curvature_aux = endpoint_loss.new_zeros(())
        curvature_pass_rate = endpoint_loss.new_zeros(())
    curvature_weighted = curvature_aux * curvature_weight
    endpoint_weight = endpoint_loss_weight
    loss = flow_loss + endpoint_weight * endpoint_loss + curvature_weighted + location_weight * location_loss
    terms = {
        "location": location_loss.detach(),
        "flow": flow_loss.detach(),
        "endpoint": endpoint_loss.detach(),
        "curvature_aux": curvature_aux.detach(),
        "curvature_weighted": curvature_weighted.detach(),
        "endpoint_curvature_pass_rate": curvature_pass_rate.detach(),
    }
    terms["raw_flow_mse"] = per_sample_mse.detach().mean()
    return loss, terms


def stage1_step(model, batch, optimizer, device, *, generator=None, **objective):
    """Update once using only admitted demonstrations and their observations."""
    model.train()
    target = batch["path_coordinates"].to(device)
    source = torch.randn(target.shape, dtype=target.dtype, device=device, generator=generator)
    optimizer.zero_grad(set_to_none=True)
    loss, terms = meanflow_transport_loss(
        model, batch["map"], batch["start_pose"], batch["goal_pose"],
        source, target, device, generator=generator, **objective,
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Stage 1 loss")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"loss": float(loss.detach()), "gradient_norm": float(gradient_norm), **{
        name: float(value) for name, value in terms.items()
    }}


@torch.no_grad()
def validate_stage1(model, loader, device, seed):
    """Score the fixed one-step proposals on endpoint-only survey masks."""
    from .dataset import trajectory_is_allowed

    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    failures = attempts = 0
    for batch in loader:
        start, goal = normalize_poses(batch["start_pose"], batch["goal_pose"], model.coordinate_scale, device)
        source = torch.randn(len(start), model.num_edges, 2, device=device, generator=generator)
        state = model.sample_one_step(batch["map"].to(device), start, goal, source, return_state=True)
        paths = model.evaluate_trajectory_state(state, start, goal)["position"].cpu().numpy()
        for path, mask, connected in zip(paths, batch["mask"].numpy(), batch["config_space_connected"]):
            failures += int(not connected or not trajectory_is_allowed(path, mask))
        attempts += len(paths)
    return {"mask_failure_rate": failures / attempts, "failures": failures, "contexts": attempts}


def train_stage1(config, device):
    import json

    from torch.utils.data import DataLoader
    from path_meanflow.geometry.target_fit import ConstrainedTargetCache, TARGET_SEMANTICS, collate_admitted_targets
    from path_meanflow.models.transformer import PathMeanFlowTransformer
    from .checkpoints import save_checkpoint
    from .dataset import ForestDataset, limit_contexts

    output = config.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("stage1_*.pth")):
        raise FileExistsError(f"Stage 1 output already contains checkpoints: {output}")
    train = ForestDataset(
        config.dataset.root, config.dataset.train_split, extra_obstacles=config.extra_obstacles,
        p_mask=config.p_mask, mask_seed=config.mask_seed, with_stability=False,
        target_cache=ConstrainedTargetCache(config.target_cache / config.dataset.train_split),
    )
    validation = ForestDataset(
        config.dataset.root, config.dataset.validation_split, extra_obstacles=config.validation_extra_obstacles,
        p_mask=config.p_mask, mask_seed=config.mask_seed, with_stability=False,
    )
    workers = dict(num_workers=config.num_workers, pin_memory=device.type == "cuda")
    if config.num_workers:
        # The constrained fitter uses CPU autograd in worker processes.
        workers.update(multiprocessing_context="spawn", persistent_workers=True)
    train_loader = DataLoader(limit_contexts(train, config.max_contexts), batch_size=config.batch_size,
                              shuffle=True, collate_fn=collate_admitted_targets, **workers)
    validation_loader = DataLoader(limit_contexts(validation, config.max_contexts),
                                   batch_size=config.batch_size, **workers)
    model = PathMeanFlowTransformer(**config.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    best = float("inf")
    updates = 0
    history = []
    for epoch in range(config.epochs):
        train.mask_epoch.fill_(epoch)
        sums = {}
        attempted = used = 0
        reasons = {}
        for batch in train_loader:
            admission = batch.pop("_target_admission")
            attempted += admission["attempted"]
            for reason, count in admission["reasons"].items():
                reasons[reason] = reasons.get(reason, 0) + count
            count = admission["used"]
            if not count:
                continue
            metrics = stage1_step(model, batch, optimizer, device, **config.objective)
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + value * count
            used += count
            updates += 1
        if not used:
            raise RuntimeError(f"Stage 1 admitted none of the {attempted} attempted targets")
        scores = validate_stage1(model, validation_loader, device, config.seed)
        record = dict(epoch=epoch + 1, updates=updates, attempted=attempted, admitted=used, rejected=attempted-used,
                      rejection_reasons=reasons, training={k: v / used for k, v in sums.items()}, validation=scores)
        history.append(record)
        print("stage1 " + json.dumps(record, allow_nan=False), flush=True)
        metadata = dict(
            stage="stage1", epoch=epoch + 1, global_update=updates, observation=config.observation,
            extra_obstacles=config.extra_obstacles, demo_target_semantics=TARGET_SEMANTICS,
            optimizer_state_dict=optimizer.state_dict(), metrics=record,
            stage1_environment_split={"train": list(train.environments), "validation": list(validation.environments)},
            training_config=config.as_metadata(),
        )
        save_checkpoint(output / f"stage1_epoch_{epoch + 1:03d}.pth", model, config.model, **metadata)
        if scores["mask_failure_rate"] < best:
            best = scores["mask_failure_rate"]
            save_checkpoint(output / "stage1_best.pth", model, config.model, **metadata)
        (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    return history
