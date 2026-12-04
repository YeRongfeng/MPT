"""Stage 2 one-step differentiable safety fine-tuning with normalized MGDA."""

import torch

from path_meanflow.config import CANONICAL_MAP_CONFIG, MAP_CONFIG, SAFETY_COST_CONFIG
from path_meanflow.geometry.poses import decanonicalize_geometry, normalize_poses
from path_meanflow.geometry.raster import polyline_cells
from path_meanflow.physics.mgda import OBJECTIVES, combine_parameter_gradients
from path_meanflow.physics.safety_cost import differentiable_safety_cost
from path_meanflow.physics.sampling import build_signed_mask_distance_map
from .dataset import counterfactual_observation


def stage2_forward(
    model,
    batch,
    device,
    *,
    sources_per_context,
    source_generator=None,
    source=None,
    curvature_limit=None,
    curvature_safe_limit=None,
    curvature_softplus_beta=None,
    curvature_num_points=None,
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
    curvature_derivatives = None
    if curvature_num_points is not None and curvature_num_points != geometry["position"].shape[1]:
        # These controls are in meters. Curvature is invariant to the rotation into world coordinates.
        curvature_derivatives = model.curvature_training_derivatives(geometry["control_points"], curvature_num_points)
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
        curvature_derivatives=curvature_derivatives,
        mask=mask_k,
        signed_mask_distance_map=signed_mask,
        mask_trajectory=geometry["position"],
        mask_map_info=CANONICAL_MAP_CONFIG.cost_map_info(),
        return_per_sample=True,
        return_components=True,
        curvature_limit=curvature_limit,
        curvature_safe_limit=curvature_safe_limit,
        curvature_softplus_beta=curvature_softplus_beta,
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


@torch.no_grad()
def counterfactual_pair_batch(model, batch, device, *, sources_per_context, source_generator, rng,
                              extra_clutter_prob, counterfactual_pairs_per_batch=None):
    """Interleave the paired prefix and append ordinary contexts unchanged."""
    contexts = len(batch["map"])
    pairs = contexts if counterfactual_pairs_per_batch is None else counterfactual_pairs_per_batch
    repeats = sources_per_context
    source = torch.randn(contexts, repeats, model.num_edges, 2, device=device, generator=source_generator)
    start, goal = normalize_poses(
        batch["start_pose"][:pairs].repeat_interleave(repeats, dim=0),
        batch["goal_pose"][:pairs].repeat_interleave(repeats, dim=0), model.coordinate_scale, device,
    )
    maps = batch["map"][:pairs].to(device).repeat_interleave(repeats, dim=0)
    state = model.sample_one_step(maps, start, goal, source[:pairs].flatten(0, 1), return_state=True)
    paths = model.evaluate_trajectory_state(state, start, goal)["position"]
    paths = paths.unflatten(0, (pairs, repeats)).cpu().numpy()
    grid = CANONICAL_MAP_CONFIG
    signed_masks = build_signed_mask_distance_map(batch["mask"][:pairs], grid.cost_map_info()).numpy()
    order = torch.cat((torch.arange(pairs).repeat_interleave(2), torch.arange(pairs, contexts)))
    paired = {key: batch[key][order] for key in (
        "map", "mask", "start_pose", "goal_pose", "physical_start_pose", "physical_goal_pose", "cost_map",
    )}
    hits = 0
    for index, candidates in enumerate(paths):
        clearance = []
        for path in candidates:
            cells, inside = polyline_cells(path, grid.map_shape, grid.bounds, grid.resolution)
            clearance.append(float(signed_masks[index][cells].min()) if inside else -float("inf"))
        safe = [candidate for candidate, minimum in enumerate(clearance) if minimum > 0.0]
        chosen = (rng.choice(safe) if safe and pairs == contexts
                  else max(range(repeats), key=clearance.__getitem__))
        encoded, mask, placed = counterfactual_observation(
            batch, index, candidates[chosen], rng, extra_clutter_prob,
        )
        paired["map"][2 * index + 1] = encoded
        paired["mask"][2 * index + 1] = mask
        hits += placed
    return paired, source[order.to(device)].flatten(0, 1), hits / pairs


def stage2_step(model, batch, optimizer, device, *, sources_per_context, source_generator, curvature_limit,
                grad_clip_norm=1.0, curvature_safe_limit=None, curvature_softplus_beta=None,
                curvature_num_points=None, counterfactual_rng=None, counterfactual_extra_clutter_prob=0.5,
                counterfactual_pairs_per_batch=None):
    """Optimize the deployed one-step endpoint using full-parameter F/S/K gradients."""
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    source = None
    pairing_metrics = {}
    if counterfactual_rng is not None:
        pairs = len(batch["map"]) if counterfactual_pairs_per_batch is None else counterfactual_pairs_per_batch
        batch, source, placed_ratio = counterfactual_pair_batch(
            model, batch, device, sources_per_context=sources_per_context, source_generator=source_generator,
            rng=counterfactual_rng, extra_clutter_prob=counterfactual_extra_clutter_prob,
            counterfactual_pairs_per_batch=counterfactual_pairs_per_batch,
        )
        pairing_metrics["cf_placed_ratio"] = placed_ratio
    output = stage2_forward(
        model, batch, device, sources_per_context=sources_per_context,
        source_generator=source_generator, source=source, curvature_limit=curvature_limit,
        curvature_safe_limit=curvature_safe_limit, curvature_softplus_beta=curvature_softplus_beta,
        curvature_num_points=curvature_num_points,
    )
    loss = output["task_cost"].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Stage 2 task cost")
    metrics = combine_parameter_gradients(model, output, device)
    if counterfactual_rng is not None:
        for label, component in OBJECTIVES:
            values = output["components"][component].detach()[:2 * pairs * sources_per_context]
            means = values.reshape(pairs, 2, sources_per_context).mean(dim=(0, 2))
            pairing_metrics[f"base_L_{label}"], pairing_metrics[f"cf_L_{label}"] = means.tolist()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return dict(task_cost=float(loss.detach()), gradient_norm=float(norm), **metrics, **pairing_metrics)


def train_stage2(config, device, *, resume_checkpoint=None):
    from dataclasses import replace
    import json
    from pathlib import Path
    from shutil import copyfile
    import numpy as np

    from torch.utils.data import DataLoader, Subset
    from .checkpoints import CANONICALIZATION_SEMANTICS, load_checkpoint, model_from_checkpoint, save_checkpoint
    from .dataset import ForestDataset, limit_contexts, validation_indices
    from .stage2_validation import validate_stage2, validation_is_admissible, validation_key

    output = config.output
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.json"
    resume_checkpoint = resume_checkpoint if resume_checkpoint is not None else config.resume_checkpoint
    source_run = None if resume_checkpoint is None else Path(resume_checkpoint).resolve().parent
    new_output = source_run != output.resolve()
    if new_output and (any(output.glob("stage2_*.pth")) or any(
        (output / f"step_{update}.pth").exists() for update in config.milestone_updates
    )):
        raise FileExistsError(f"Stage 2 output already contains checkpoints: {output}")
    if resume_checkpoint is None:
        prior = load_checkpoint(config.prior_checkpoint)
        accepted_stages = ("stage1", "stage2") if config.allow_stage2_warmstart else ("stage1",)
    else:
        prior = load_checkpoint(resume_checkpoint)
        accepted_stages = ("stage2",)
    if (prior.get("stage") not in accepted_stages or prior.get("canonicalization_semantics") != CANONICALIZATION_SEMANTICS
            or prior.get("observation") != config.observation):
        raise ValueError(f"Stage 2 needs a task-aligned survey checkpoint from {accepted_stages}")
    safety_config = replace(SAFETY_COST_CONFIG, curvature_limit=config.curvature_limit).to_dict()
    expected_safety = SAFETY_COST_CONFIG.to_dict() if resume_checkpoint is None else safety_config
    if prior.get("safety_cost_config") != expected_safety:
        raise ValueError("Prior and Stage 2 physical settings differ")
    model_args = prior["model_args"]
    model = model_from_checkpoint(prior, device)
    split = prior.get("stage1_environment_split", {})
    if not split.get("train") or not split.get("validation"):
        raise ValueError("Stage 1 checkpoint must record the training and validation environments")
    settings = dict(p_mask=config.p_mask, mask_seed=config.mask_seed)
    pairs = config.counterfactual_pairs_per_batch if config.counterfactual_pairing else None
    hybrid = pairs is not None and pairs < config.batch_size
    train = ForestDataset(config.dataset.root, config.dataset.train_split, environments=split["train"],
                          extra_obstacles="none" if config.counterfactual_pairing and not hybrid else config.extra_obstacles,
                          counterfactual_pairing=config.counterfactual_pairing,
                          counterfactual_pairs_per_batch=pairs if hybrid else None, **settings)
    validation = ForestDataset(config.dataset.root, config.dataset.validation_split,
                               environments=split["validation"], **settings,
                               extra_obstacles="corridor_dynamic" if config.counterfactual_pairing else config.extra_obstacles)
    data_generator = torch.Generator().manual_seed(config.seed + 60_000)
    source_generator = torch.Generator(device=device).manual_seed(config.seed + 80_000)
    pairing_rng = np.random.default_rng(config.seed + 100_000) if config.counterfactual_pairing else None
    train_loader = DataLoader(limit_contexts(train, config.max_contexts), batch_size=config.batch_size, shuffle=True,
                              generator=data_generator, num_workers=config.num_workers)
    indices = validation_indices(validation, config.validation_contexts, config.seed + 70_000)
    validation_loader = DataLoader(Subset(validation, indices), batch_size=config.batch_size,
                                   num_workers=config.num_workers)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    evaluation_options = dict(sources_per_context=config.validation_sources, seed=config.seed + 90_000,
                              curvature_limit=config.curvature_limit)
    if resume_checkpoint is None:
        del prior
        baseline, snapshot = validate_stage2(model, validation_loader, device, **evaluation_options, return_snapshot=True)
        best = validation_key(baseline)
        history = [dict(update=0, validation=baseline, admissible=True)]
        print("stage2 " + json.dumps(history[0], allow_nan=False), flush=True)
        steps = []
        update = 0
        first_epoch = 1
        epoch_batches_consumed = 0
        epoch_data_generator_state = data_generator.get_state()
        saved_data_generator_state = None
    else:
        update = prior["stage2_global_update"]
        first_epoch = prior["epoch"]
        saved_history = json.loads((source_run / history_path.name).read_text())
        history, steps = saved_history["validation"], saved_history["steps"]
        if not steps or update != steps[-1]["update"] or update != history[-1]["update"]:
            raise ValueError("Resume checkpoint must match the latest completed update")
        if config.max_updates <= update or config.epochs < first_epoch:
            raise ValueError("Resume requires a larger update budget and enough epochs")
        budget_fields = {"epochs", "max_updates", "milestone_updates", "optimizer_milestone_updates",
                         "output", "resume_checkpoint"}
        if any(value != prior["training_config"].get(key) for key, value in config.as_metadata().items()
               if key not in budget_fields) or indices != prior["fixed_validation_indices"]:
            raise ValueError("Resume must preserve the original training recipe and validation tasks")
        baseline, snapshot = prior["baseline_validation"], prior["paired_baseline"]
        best = max(validation_key(record["validation"]) for record in history if record["admissible"])
        if "optimizer_state_dict" not in prior:
            raise ValueError("Resume requires a checkpoint with optimizer state")
        optimizer.load_state_dict(prior["optimizer_state_dict"])
        source_generator.set_state(prior["source_generator_state"])
        epoch_data_generator_state = prior["epoch_data_generator_state"]
        saved_data_generator_state = prior["data_generator_state"]
        data_generator.set_state(epoch_data_generator_state)
        epoch_batches_consumed = prior["epoch_batches_consumed"]
        if pairing_rng is not None:
            pairing_rng.bit_generator.state = prior["pairing_rng_state"]
        del prior
        print(f"stage2 resume update={update} epoch={first_epoch} batches={epoch_batches_consumed}", flush=True)

    def save(name, scores, epoch, *, save_optimizer=True):
        optimizer_state = {"optimizer_state_dict": optimizer.state_dict()} if save_optimizer else {}
        save_checkpoint(
            output / name, model, model_args, stage="stage2", epoch=epoch, stage2_global_update=update,
            observation=config.observation, extra_obstacles=config.extra_obstacles,
            source_checkpoint=str(config.prior_checkpoint), training_config=config.as_metadata(),
            stage1_environment_split=split, fixed_validation_indices=indices,
            validation=scores, baseline_validation=baseline, paired_baseline=snapshot,
            safety_cost_config=safety_config,
            data_generator_state=data_generator.get_state(),
            source_generator_state=source_generator.get_state(),
            pairing_rng_state=None if pairing_rng is None else pairing_rng.bit_generator.state,
            epoch_data_generator_state=epoch_data_generator_state,
            epoch_batches_consumed=epoch_batches_consumed,
            **optimizer_state,
        )

    def save_history():
        temporary = history_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"steps": steps, "validation": history}, indent=2, allow_nan=False) + "\n")
        temporary.replace(history_path)

    if resume_checkpoint is None:
        save("stage2_best.pth", baseline, 0)
    elif new_output:
        copyfile(source_run / "stage2_best.pth", output / "stage2_best.pth")
    last_evaluation = update
    start_update = update
    resume_batches = epoch_batches_consumed
    for epoch in range(first_epoch, config.epochs + 1):
        train.epoch_variant = epoch
        epoch_data_generator_state = data_generator.get_state()
        batches = iter(train_loader)
        if epoch == first_epoch and resume_batches:
            # Recreate the saved epoch's shuffle before skipping consumed batches.
            for _ in range(resume_batches):
                next(batches)
            if not torch.equal(data_generator.get_state(), saved_data_generator_state):
                raise ValueError("Replayed Stage 2 data generator differs from the checkpoint")
        else:
            resume_batches = 0
        for epoch_batches_consumed, batch in enumerate(batches, resume_batches + 1):
            admitted = _admit_stage2_mask_batch(batch)
            if admitted is None or (config.counterfactual_pairing and len(admitted["map"]) < config.batch_size):
                continue
            if hybrid and len(set(admitted["environment"])) != config.batch_size:
                continue
            metrics = stage2_step(
                model, admitted, optimizer, device, sources_per_context=config.sources_per_context,
                source_generator=source_generator, curvature_limit=config.curvature_limit,
                grad_clip_norm=config.grad_clip_norm,
                curvature_safe_limit=config.curvature_safe_limit, curvature_softplus_beta=config.curvature_softplus_beta,
                curvature_num_points=config.curvature_num_points, counterfactual_rng=pairing_rng,
                counterfactual_extra_clutter_prob=config.counterfactual_extra_clutter_prob,
                counterfactual_pairs_per_batch=pairs,
            )
            update += 1
            entry = dict(update=update, attempted=len(batch["map"]), admitted=len(admitted["map"]), **metrics)
            steps.append(entry)
            if config.counterfactual_pairing or update == 1 or update % config.eval_every_updates == 0:
                print("stage2 train " + json.dumps(entry, allow_nan=False), flush=True)
            milestone = update in config.milestone_updates
            if update % config.eval_every_updates == 0 or update == config.max_updates or milestone:
                scores = validate_stage2(model, validation_loader, device, baseline_snapshot=snapshot,
                                         **evaluation_options)
                admissible = validation_is_admissible(scores, config.max_regression_rate)
                if admissible and validation_key(scores) > best:
                    best = validation_key(scores)
                    save("stage2_best.pth", scores, epoch)
                save("stage2_last.pth", scores, epoch)
                if milestone:
                    save(f"step_{update}.pth", scores, epoch,
                         save_optimizer=(config.optimizer_milestone_updates is None
                                         or update in config.optimizer_milestone_updates))
                record = dict(update=update, epoch=epoch, validation=scores, admissible=admissible)
                history.append(record)
                if resume_checkpoint is not None:
                    save_history()
                print("stage2 " + json.dumps(record, allow_nan=False), flush=True)
                last_evaluation = update
            if update == config.max_updates:
                break
        if update == config.max_updates:
            break
    if update == start_update:
        raise RuntimeError("Stage 2 admitted no training contexts")
    if last_evaluation != update:
        scores = validate_stage2(model, validation_loader, device, baseline_snapshot=snapshot, **evaluation_options)
        admissible = validation_is_admissible(scores, config.max_regression_rate)
        if admissible and validation_key(scores) > best:
            save("stage2_best.pth", scores, epoch)
        save("stage2_last.pth", scores, epoch)
        history.append(dict(update=update, epoch=epoch, validation=scores, admissible=admissible))
    save_history()
    return history
