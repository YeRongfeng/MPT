"""Stage 2 one-step differentiable safety fine-tuning with normalized MGDA."""

import torch

from path_meanflow.config import CANONICAL_MAP_CONFIG, MAP_CONFIG, SAFETY_COST_CONFIG
from path_meanflow.geometry.poses import decanonicalize_geometry, normalize_poses
from path_meanflow.physics.mgda import combine_parameter_gradients
from path_meanflow.physics.safety_cost import differentiable_safety_cost
from path_meanflow.physics.sampling import build_signed_mask_distance_map


def stage2_forward(
    model,
    batch,
    device,
    *,
    sources_per_context,
    source_generator=None,
    source=None,
    curvature_limit=None,
):
    """Differentiable sampled-state forward pass and privileged task cost."""
    curvature_limit = float(SAFETY_COST_CONFIG.curvature_limit if curvature_limit is None else curvature_limit)
    map_input = batch["map"].float().to(device)
    start_pose = batch["start_pose"].float().to(device)
    goal_pose = batch["goal_pose"].float().to(device)
    physical_start = batch.get("physical_start_pose", batch["start_pose"]).float().to(device)
    physical_goal = batch.get("physical_goal_pose", batch["goal_pose"]).float().to(device)
    cost_map = batch["cost_map"].float().to(device) if "cost_map" in batch else None
    mask = batch["mask"].float().to(device)
    contexts = map_input.shape[0]
    repeats = int(sources_per_context)

    map_k = map_input.repeat_interleave(repeats, dim=0)
    start_k = start_pose.repeat_interleave(repeats, dim=0)
    goal_k = goal_pose.repeat_interleave(repeats, dim=0)
    physical_start_k = physical_start.repeat_interleave(repeats, dim=0)
    physical_goal_k = physical_goal.repeat_interleave(repeats, dim=0)
    cost_map_k = cost_map.repeat_interleave(repeats, dim=0) if cost_map is not None else None
    mask_k = mask.repeat_interleave(repeats, dim=0)
    signed_mask = build_signed_mask_distance_map(
        mask,
        CANONICAL_MAP_CONFIG.cost_map_info(),
        device=device,
    ).repeat_interleave(repeats, dim=0)
    start_model, goal_model = normalize_poses(
        start_k,
        goal_k,
        model.coordinate_scale,
        device,
    )
    count = contexts * repeats
    if source is None:
        if source_generator is None:
            raise ValueError(
                "Either source or source_generator must be provided"
            )
        source = torch.randn(
            count,
            model.num_edges,
            2,
            dtype=map_k.dtype,
            device=device,
            generator=source_generator,
        )
    else:
        source = torch.as_tensor(
            source,
            dtype=map_k.dtype,
            device=device,
        )
        expected_shape = (count, model.num_edges, 2)
        if tuple(source.shape) != expected_shape:
            raise ValueError(
                f"Explicit source must have shape {expected_shape}, "
                f"got {tuple(source.shape)}"
            )
    source = model.validate_path_coordinates(source)

    state = model.sample_one_step(map_k, start_model, goal_model, source, return_state=True)
    geometry = model.evaluate_trajectory_state(
        state,
        start_model,
        goal_model,
    )
    curvature_audit = model.audit_trajectory_state_curvature(
        state,
        start_model,
        goal_model,
    )
    physical_geometry = decanonicalize_geometry(geometry, physical_start_k, physical_goal_k)
    _, components = differentiable_safety_cost(
        physical_geometry["position"],
        physical_start_k,
        physical_goal_k,
        cost_map_k,
        MAP_CONFIG.cost_map_info(),
        analytic_yaw=physical_geometry["yaw"],
        analytic_curvature=physical_geometry["curvature"],
        analytic_first_derivative=physical_geometry["first_derivative"],
        analytic_second_derivative=physical_geometry["second_derivative"],
        mask=mask_k,
        signed_mask_distance_map=signed_mask,
        mask_trajectory=geometry["position"],
        mask_map_info=CANONICAL_MAP_CONFIG.cost_map_info(),
        return_per_sample=True,
        return_components=True,
        curvature_limit=curvature_limit,
    )
    return {
        "state": state,
        "source": source,
        "geometry": geometry,
        "physical_geometry": physical_geometry,
        "curvature_audit": curvature_audit,
        "components": components,
        "task_cost": components["task_cost"],
        "start_pose": start_k,
        "goal_pose": goal_k,
        "physical_start_pose": physical_start_k,
        "physical_goal_pose": physical_goal_k,
        "cost_map": cost_map_k,
        "mask": mask_k,
        "signed_mask_distance": signed_mask,
        "condition_ids": torch.arange(
            contexts, dtype=torch.long, device=device
        ).repeat_interleave(repeats),
        "contexts": contexts,
        "sources_per_context": repeats,
        "curvature_limit": curvature_limit,
    }



def _admit_stage2_mask_batch(batch):
    """Skip training contexts disconnected even with the complete UAV survey."""
    admitted = batch.get("config_space_connected")
    if admitted is None or bool(admitted.all()):
        return batch
    if not bool(admitted.any()):
        return None
    return {
        key: (value[admitted] if isinstance(value, torch.Tensor) else
              [item for item, keep in zip(value, admitted) if keep])
        for key, value in batch.items()
    }


def stage2_step(model, batch, optimizer, device, *, sources_per_context, source_generator, curvature_limit,
                grad_clip_norm=1.0):
    """Optimize the deployed one-step endpoint using full-parameter F/S/K gradients."""
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    output = stage2_forward(
        model, batch, device, sources_per_context=sources_per_context,
        source_generator=source_generator, curvature_limit=curvature_limit,
    )
    loss = output["task_cost"].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Stage 2 task cost")
    metrics = combine_parameter_gradients(model, output, device)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return dict(task_cost=float(loss.detach()), gradient_norm=float(norm), **metrics)


def train_stage2(config, device):
    from dataclasses import replace
    import json

    from torch.utils.data import DataLoader, Subset
    from .checkpoints import CANONICALIZATION_SEMANTICS, load_checkpoint, model_from_checkpoint, save_checkpoint
    from .dataset import ForestDataset, limit_contexts, validation_indices
    from .stage2_validation import validate_stage2, validation_is_admissible, validation_key

    output = config.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("stage2_*.pth")):
        raise FileExistsError(f"Stage 2 output already contains checkpoints: {output}")
    prior = load_checkpoint(config.prior_checkpoint)
    if (prior.get("stage") != "stage1" or prior.get("canonicalization_semantics") != CANONICALIZATION_SEMANTICS
            or prior.get("observation") != config.observation):
        raise ValueError("Stage 2 needs a task-aligned Stage 1 survey checkpoint")
    if prior.get("safety_cost_config") != SAFETY_COST_CONFIG.to_dict():
        raise ValueError("Stage 1 and Stage 2 physical settings differ")
    model_args = prior["model_args"]
    model = model_from_checkpoint(prior, device)
    split = prior.get("stage1_environment_split", {})
    if not split.get("train") or not split.get("validation"):
        raise ValueError("Stage 1 checkpoint must record the training and validation environments")
    settings = dict(extra_obstacles=config.extra_obstacles, p_mask=config.p_mask, mask_seed=config.mask_seed)
    train = ForestDataset(config.dataset.root, config.dataset.train_split, environments=split["train"], **settings)
    validation = ForestDataset(config.dataset.root, config.dataset.validation_split,
                               environments=split["validation"], **settings)
    del prior

    data_generator = torch.Generator().manual_seed(config.seed + 60_000)
    source_generator = torch.Generator(device=device).manual_seed(config.seed + 80_000)
    train_loader = DataLoader(limit_contexts(train, config.max_contexts), batch_size=config.batch_size, shuffle=True,
                              generator=data_generator, num_workers=config.num_workers)
    indices = validation_indices(validation, config.validation_contexts, config.seed + 70_000)
    validation_loader = DataLoader(Subset(validation, indices), batch_size=config.batch_size,
                                   num_workers=config.num_workers)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    evaluation_options = dict(sources_per_context=config.validation_sources, seed=config.seed + 90_000,
                              curvature_limit=config.curvature_limit)
    baseline, snapshot = validate_stage2(model, validation_loader, device, **evaluation_options, return_snapshot=True)
    best = validation_key(baseline)
    history = [dict(update=0, validation=baseline, admissible=True)]
    print("stage2 " + json.dumps(history[0], allow_nan=False), flush=True)
    update = 0

    def save(name, scores, epoch):
        save_checkpoint(
            output / name, model, model_args, stage="stage2", epoch=epoch, stage2_global_update=update,
            observation=config.observation, extra_obstacles=config.extra_obstacles,
            source_checkpoint=str(config.prior_checkpoint), training_config=config.as_metadata(),
            stage1_environment_split=split, fixed_validation_indices=indices,
            validation=scores, baseline_validation=baseline, paired_baseline=snapshot,
            safety_cost_config=replace(SAFETY_COST_CONFIG, curvature_limit=config.curvature_limit).to_dict(),
            optimizer_state_dict=optimizer.state_dict(), data_generator_state=data_generator.get_state(),
            source_generator_state=source_generator.get_state(),
        )

    save("stage2_best.pth", baseline, 0)
    last_evaluation = 0
    steps = []
    for epoch in range(1, config.epochs + 1):
        train.epoch_variant = epoch
        for batch in train_loader:
            admitted = _admit_stage2_mask_batch(batch)
            if admitted is None:
                continue
            metrics = stage2_step(
                model, admitted, optimizer, device, sources_per_context=config.sources_per_context,
                source_generator=source_generator, curvature_limit=config.curvature_limit,
                grad_clip_norm=config.grad_clip_norm,
            )
            update += 1
            entry = dict(update=update, attempted=len(batch["map"]), admitted=len(admitted["map"]), **metrics)
            steps.append(entry)
            if update == 1 or update % config.eval_every_updates == 0:
                print("stage2 train " + json.dumps(entry, allow_nan=False), flush=True)
            if update % config.eval_every_updates == 0 or update == config.max_updates:
                scores = validate_stage2(model, validation_loader, device, baseline_snapshot=snapshot,
                                         **evaluation_options)
                admissible = validation_is_admissible(scores, config.max_regression_rate)
                if admissible and validation_key(scores) > best:
                    best = validation_key(scores)
                    save("stage2_best.pth", scores, epoch)
                save("stage2_last.pth", scores, epoch)
                record = dict(update=update, epoch=epoch, validation=scores, admissible=admissible)
                history.append(record)
                print("stage2 " + json.dumps(record, allow_nan=False), flush=True)
                last_evaluation = update
            if update == config.max_updates:
                break
        if update == config.max_updates:
            break
    if not update:
        raise RuntimeError("Stage 2 admitted no training contexts")
    if last_evaluation != update:
        scores = validate_stage2(model, validation_loader, device, baseline_snapshot=snapshot, **evaluation_options)
        admissible = validation_is_admissible(scores, config.max_regression_rate)
        if admissible and validation_key(scores) > best:
            save("stage2_best.pth", scores, epoch)
        save("stage2_last.pth", scores, epoch)
        history.append(dict(update=update, epoch=epoch, validation=scores, admissible=admissible))
    (output / "history.json").write_text(json.dumps({"steps": steps, "validation": history},
                                                   indent=2, allow_nan=False) + "\n")
    return history
