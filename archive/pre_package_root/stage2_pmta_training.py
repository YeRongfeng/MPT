"""Random-interval physical MeanFlow trajectory-adjoint Stage 2 training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jvp
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataLoader_dit import (
    CANONICALIZATION_SEMANTICS,
    CANONICAL_MASK_COMPOSITION_SEMANTICS,
    CANONICAL_OUTPUT_BOUNDS,
    MASK_INPUT_SEMANTICS,
    MASK_NOISE_STD,
    STAGE2_MASK_GENERATION_SEMANTICS,
)
from grad_optimizer import (
    PRIVILEGED_COST_SEMANTICS,
    build_signed_mask_distance_map,
    privileged_cost_contract,
    privileged_planning_cost,
)
from map_config import CANONICAL_MAP_CONFIG, MAP_CONFIG
from mgda_utils import solve_mgda_active_set
from posterior_pipeline import (
    DEMO_TARGET_SEMANTICS,
    DIRECT_COST_CONTEXT_SEMANTICS,
    DIRECT_COST_MGDA_COMPONENTS,
    DirectCostEpochDataset,
    REPRESENTATION_SEMANTIC_VERSION,
    _admit_stage2_mask_batch,
    _decanonicalize_geometry,
    _direct_cost_validation_is_admissible,
    _direct_cost_validation_key,
    _direct_cost_epoch_statistics,
    _log_numeric_tree,
    _make_tensorboard_writer,
    _mask_generation_semantics,
    _pcseg_mask_metadata,
    _require_canonicalization_semantics,
    _require_current_mask_semantics,
    _require_demo_target_semantics,
    _require_main_method_model,
    _require_mask_configuration,
    _require_privileged_cost_semantics,
    _require_stage2_prior_physical_config,
    _uav_survey_semantics,
    evaluate_direct_cost_stage2,
    fixed_validation_indices_per_environment,
    load_model,
    make_partial_dataset,
    normalize_poses,
    save_checkpoint,
    stage2_environment_selection,
)


PMTA_STAGE2_SEMANTICS = (
    "pmta_frozen_induced_flow_vjp_random_interval_raw_FSK_mgda_v1"
)
PMTA_TRAINING_PROTOCOL_SEMANTICS = (
    "pmta_same_frozen_flow_logit_normal_t_uniform_r_detached_jvp_sgd_v1"
)
PMTA_STAGE = "stage2_pmta_random_interval"


def _pmta_config_from_args(args):
    return {
        "epochs": int(args.stage2_epochs),
        "learning_rate": float(args.stage2_lr),
        "batch_size": int(args.stage2_batch_size),
        "sources_per_context": int(args.stage2_sources_per_context),
        "grad_clip_norm": float(args.stage2_grad_clip_norm),
        "max_updates": args.stage2_max_updates,
        "eval_every_updates": int(args.stage2_eval_every_updates),
        "validation_contexts": int(args.stage2_validation_contexts),
        "validation_sources": int(args.stage2_validation_sources),
        "p_mask": float(args.stage2_p_mask),
        "split_seed": int(args.stage2_split_seed),
        "train_environments": int(args.stage2_train_environments),
        "validation_environments": int(args.stage2_validation_environments),
        "validation_data": str(Path(args.stage2_validation_data).resolve()),
        "validation_split": str(args.stage2_validation_split),
        "max_regression_rate": float(args.stage2_max_regression_rate),
        "use_mgda": bool(args.stage2_use_mgda),
        "flow_steps_per_segment": int(args.stage2_pmta_flow_steps),
        "time_measure": "stage1_logit_normal",
        "interval_start_measure": "uniform_on_0_t",
        "time_importance_weight": 1.0,
        "induced_velocity_jvp_backward": "detached_clamped_5",
        "rollout_integrator": "explicit_euler",
    }


def _make_pmta_optimizer(model, args):
    if not bool(args.stage2_use_mgda):
        raise ValueError("PMTA Stage 2 requires MGDA")
    return torch.optim.SGD(
        model.parameters(),
        lr=float(args.stage2_lr),
        momentum=0.0,
        weight_decay=0.0,
    )


def _require_pmta_resume_protocol(checkpoint_data, args):
    if checkpoint_data.get("stage") != PMTA_STAGE:
        raise ValueError("PMTA resume requires a PMTA stage2_last.pth")
    if (
        checkpoint_data.get("stage2_objective_semantics")
        != PMTA_STAGE2_SEMANTICS
    ):
        raise ValueError("PMTA objective semantics mismatch")
    if (
        checkpoint_data.get("stage2_training_protocol_semantics")
        != PMTA_TRAINING_PROTOCOL_SEMANTICS
    ):
        raise ValueError("PMTA training protocol semantics mismatch")
    stored = checkpoint_data.get("pmta_config") or {}
    current = _pmta_config_from_args(args)
    for key, value in current.items():
        if key in {"epochs", "max_updates"}:
            continue
        stored_value = stored.get(key)
        if isinstance(value, float):
            equal = stored_value is not None and np.isclose(
                float(stored_value), value
            )
        else:
            equal = stored_value == value
        if not equal:
            raise ValueError(
                f"PMTA resume config mismatch for {key}: "
                f"checkpoint={stored_value!r}, current={value!r}"
            )


def _frozen_model_state(model):
    return {
        **{
            name: parameter.detach()
            for name, parameter in model.named_parameters()
        },
        **{name: buffer.detach() for name, buffer in model.named_buffers()},
    }


def _average_velocity(
    model,
    model_state,
    map_input,
    state,
    t,
    r,
    start_pose,
    goal_pose,
):
    predicted_x0 = functional_call(
        model,
        model_state,
        (map_input, state, t, r, start_pose, goal_pose),
    )
    predicted_x0 = model.project_zero_sum(predicted_x0)
    denominator = t[:, None, None].clamp_min(1e-5)
    return model.project_zero_sum((state - predicted_x0) / denominator)


def _frozen_instantaneous_velocity(
    model,
    frozen_state,
    map_input,
    state,
    t,
    start_pose,
    goal_pose,
):
    return _average_velocity(
        model,
        frozen_state,
        map_input,
        state,
        t,
        t,
        start_pose,
        goal_pose,
    )


def _frozen_flow_segment(
    model,
    frozen_state,
    map_input,
    initial_state,
    start_time,
    end_time,
    start_pose,
    goal_pose,
    *,
    steps,
    checkpoint_steps,
):
    """Integrate one segment of the frozen instantaneous field."""
    state = initial_state
    for step in range(int(steps)):
        fraction = float(step) / float(steps)
        next_fraction = float(step + 1) / float(steps)
        current_time = start_time + (end_time - start_time) * fraction
        next_time = start_time + (end_time - start_time) * next_fraction

        def velocity_fn(state_arg, time_arg):
            return _frozen_instantaneous_velocity(
                model,
                frozen_state,
                map_input,
                state_arg,
                time_arg,
                start_pose,
                goal_pose,
            )

        if checkpoint_steps and torch.is_grad_enabled():
            velocity = activation_checkpoint(
                velocity_fn,
                state,
                current_time,
                use_reentrant=False,
            )
        else:
            velocity = velocity_fn(state, current_time)
        delta = (next_time - current_time)[:, None, None]
        state = model.project_zero_sum(state + delta * velocity)
    return state


def _expanded_pmta_batch(
    model,
    batch,
    device,
    *,
    sources_per_context,
    source_generator,
):
    map_input = batch["map"].float().to(device)
    start_pose = batch["start_pose"].float().to(device)
    goal_pose = batch["goal_pose"].float().to(device)
    physical_start = batch.get(
        "physical_start_pose", batch["start_pose"]
    ).float().to(device)
    physical_goal = batch.get(
        "physical_goal_pose", batch["goal_pose"]
    ).float().to(device)
    cost_map = batch["cost_map"].float().to(device)
    mask = batch["mask"].float().to(device)
    contexts = int(map_input.shape[0])
    repeats = int(sources_per_context)
    count = contexts * repeats

    expanded = {
        "map": map_input.repeat_interleave(repeats, dim=0),
        "start_pose": start_pose.repeat_interleave(repeats, dim=0),
        "goal_pose": goal_pose.repeat_interleave(repeats, dim=0),
        "physical_start_pose": physical_start.repeat_interleave(
            repeats, dim=0
        ),
        "physical_goal_pose": physical_goal.repeat_interleave(
            repeats, dim=0
        ),
        "cost_map": cost_map.repeat_interleave(repeats, dim=0),
        "mask": mask.repeat_interleave(repeats, dim=0),
        "contexts": contexts,
        "sources_per_context": repeats,
    }
    expanded["signed_mask_distance"] = build_signed_mask_distance_map(
        mask,
        CANONICAL_MAP_CONFIG.cost_map_info(),
        device=device,
    ).repeat_interleave(repeats, dim=0)
    expanded["start_model"], expanded["goal_model"] = normalize_poses(
        expanded["start_pose"],
        expanded["goal_pose"],
        model.coordinate_scale,
        device,
    )
    expanded["source"] = model.project_zero_sum(
        torch.randn(
            count,
            model.num_edges,
            2,
            dtype=expanded["map"].dtype,
            device=device,
            generator=source_generator,
        )
    )
    return expanded


def _privileged_components_from_state(model, state, expanded):
    geometry = model.evaluate_trajectory_state(
        state,
        expanded["start_model"],
        expanded["goal_model"],
    )
    physical_geometry = _decanonicalize_geometry(
        geometry,
        expanded["physical_start_pose"],
        expanded["physical_goal_pose"],
    )
    _, components = privileged_planning_cost(
        physical_geometry["position"],
        expanded["physical_start_pose"],
        expanded["physical_goal_pose"],
        expanded["cost_map"],
        MAP_CONFIG.cost_map_info(),
        analytic_yaw=physical_geometry["yaw"],
        analytic_curvature=physical_geometry["curvature"],
        analytic_first_derivative=physical_geometry["first_derivative"],
        analytic_second_derivative=physical_geometry["second_derivative"],
        mask=expanded["mask"],
        signed_mask_distance_map=expanded["signed_mask_distance"],
        mask_trajectory=geometry["position"],
        mask_map_info=CANONICAL_MAP_CONFIG.cost_map_info(),
        return_per_sample=True,
        return_components=True,
    )
    return geometry, physical_geometry, components


def _pmta_costates(x0, xt, components):
    costates = []
    endpoint_gradients = []
    for index, (_, component_name) in enumerate(DIRECT_COST_MGDA_COMPONENTS):
        endpoint_gradient = torch.autograd.grad(
            components[component_name].sum(),
            x0,
            retain_graph=True,
            create_graph=False,
        )[0]
        costate = torch.autograd.grad(
            x0,
            xt,
            grad_outputs=endpoint_gradient,
            retain_graph=index < len(DIRECT_COST_MGDA_COMPONENTS) - 1,
            create_graph=False,
        )[0]
        endpoint_gradients.append(endpoint_gradient.detach())
        costates.append(costate.detach())
    return tuple(endpoint_gradients), tuple(costates)


def _trainable_induced_velocity(
    model,
    map_input,
    xt,
    t,
    r,
    start_pose,
    goal_pose,
    frozen_tangent,
):
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def average_velocity(state_arg, t_arg, r_arg):
        return _average_velocity(
            model,
            {**parameters, **buffers},
            map_input,
            state_arg,
            t_arg,
            r_arg,
            start_pose,
            goal_pose,
        )

    with torch.backends.cuda.sdp_kernel(
        enable_flash=False,
        enable_mem_efficient=False,
        enable_math=True,
    ):
        velocity, derivative = jvp(
            average_velocity,
            (xt, t, r),
            (
                frozen_tangent,
                torch.ones_like(t),
                torch.zeros_like(r),
            ),
        )
    return model.project_zero_sum(
        velocity
        + (t - r)[:, None, None]
        * derivative.detach().clamp(-5.0, 5.0)
    )


def _pmta_mgda_update(model, induced_velocity, costates):
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    losses = [
        -(
            costate.detach() * induced_velocity
        ).flatten(start_dim=1).sum(dim=1).mean()
        for costate in costates
    ]
    if not all(bool(torch.isfinite(loss)) for loss in losses):
        raise FloatingPointError("Non-finite PMTA objective")

    gradient_tuples = []
    for index, loss in enumerate(losses):
        gradient_tuples.append(
            torch.autograd.grad(
                loss,
                parameters,
                retain_graph=index < len(losses) - 1,
                allow_unused=True,
            )
        )

    gram = torch.zeros((3, 3), dtype=torch.float64, device="cpu")
    for first_index in range(3):
        for second_index in range(first_index, 3):
            value = torch.zeros(
                (), dtype=torch.float64, device=induced_velocity.device
            )
            for first, second in zip(
                gradient_tuples[first_index],
                gradient_tuples[second_index],
            ):
                if first is not None and second is not None:
                    value = value + (
                        first.detach().float() * second.detach().float()
                    ).sum().double()
            scalar = float(value.detach().cpu())
            gram[first_index, second_index] = scalar
            gram[second_index, first_index] = scalar

    solution = solve_mgda_active_set(gram)
    alpha_values = [float(value) for value in solution["alpha"].tolist()]
    with torch.no_grad():
        for parameter, component_gradients in zip(
            parameters, zip(*gradient_tuples)
        ):
            combined = None
            for coefficient, gradient in zip(
                alpha_values, component_gradients
            ):
                if gradient is None or coefficient == 0.0:
                    continue
                contribution = gradient.detach() * coefficient
                combined = (
                    contribution
                    if combined is None
                    else combined + contribution
                )
            parameter.grad = None if combined is None else combined

    dots = gram @ solution["alpha"]
    component_norms = [
        math.sqrt(max(float(gram[index, index]), 0.0))
        for index in range(3)
    ]
    mgda_norm = math.sqrt(max(float(solution["objective"]), 0.0))
    denominator = float(np.mean(component_norms))
    return {
        "loss_F": float(losses[0].detach()),
        "loss_S": float(losses[1].detach()),
        "loss_K": float(losses[2].detach()),
        "alpha_F": alpha_values[0],
        "alpha_S": alpha_values[1],
        "alpha_K": alpha_values[2],
        "mgda_norm": mgda_norm,
        "mgda_ratio": (
            mgda_norm / denominator if denominator > 0.0 else float("nan")
        ),
        "mgda_active_set": solution["label"],
        "mgda_common_descent": all(float(value) > 0.0 for value in dots),
        "mgda_dot_F": float(dots[0]),
        "mgda_dot_S": float(dots[1]),
        "mgda_dot_K": float(dots[2]),
    }


def pmta_training_update(
    model,
    batch,
    device,
    *,
    sources_per_context,
    flow_steps,
    source_generator,
    interval_generator,
):
    """Build one frozen-flow PMTA update and install its MGDA gradient."""
    expanded = _expanded_pmta_batch(
        model,
        batch,
        device,
        sources_per_context=sources_per_context,
        source_generator=source_generator,
    )
    count = int(expanded["source"].shape[0])
    frozen_state = _frozen_model_state(model)
    t = model.sample_timesteps(
        count, device=device, generator=interval_generator
    ).detach()
    r = (
        t
        * torch.rand(
            count,
            dtype=t.dtype,
            device=device,
            generator=interval_generator,
        )
    ).detach()
    one = torch.ones_like(t)
    zero = torch.zeros_like(t)

    with torch.no_grad():
        xt_frozen = _frozen_flow_segment(
            model,
            frozen_state,
            expanded["map"],
            expanded["source"],
            one,
            t,
            expanded["start_model"],
            expanded["goal_model"],
            steps=flow_steps,
            checkpoint_steps=False,
        )
        deployment_x0 = functional_call(
            model,
            frozen_state,
            (
                expanded["map"],
                expanded["source"],
                one,
                zero,
                expanded["start_model"],
                expanded["goal_model"],
            ),
        )
        deployment_x0 = model.project_zero_sum(deployment_x0)

    xt = xt_frozen.detach().requires_grad_(True)
    x0 = _frozen_flow_segment(
        model,
        frozen_state,
        expanded["map"],
        xt,
        t,
        zero,
        expanded["start_model"],
        expanded["goal_model"],
        steps=flow_steps,
        checkpoint_steps=True,
    )
    geometry, physical_geometry, components = _privileged_components_from_state(
        model, x0, expanded
    )
    endpoint_gradients, costates = _pmta_costates(x0, xt, components)

    with torch.no_grad():
        frozen_tangent = _frozen_instantaneous_velocity(
            model,
            frozen_state,
            expanded["map"],
            xt.detach(),
            t,
            expanded["start_model"],
            expanded["goal_model"],
        )
    induced_velocity = _trainable_induced_velocity(
        model,
        expanded["map"],
        xt.detach(),
        t,
        r,
        expanded["start_model"],
        expanded["goal_model"],
        frozen_tangent,
    )
    mgda = _pmta_mgda_update(model, induced_velocity, costates)

    endpoint_gradient_norms = [
        value.flatten(start_dim=1).norm(dim=1).mean()
        for value in endpoint_gradients
    ]
    costate_norms = [
        value.flatten(start_dim=1).norm(dim=1).mean()
        for value in costates
    ]
    flow_mismatch = (deployment_x0 - x0.detach()).flatten(start_dim=1)
    metrics = {
        "task_cost": float(components["task_cost"].mean().detach()),
        "forbidden_cost": float(
            components["weighted_forbidden_region"].mean().detach()
        ),
        "stability_cost": float(
            components["weighted_stability"].mean().detach()
        ),
        "curvature_cost": float(
            components["weighted_curvature"].mean().detach()
        ),
        "time_t_mean": float(t.mean()),
        "time_r_mean": float(r.mean()),
        "interval_mean": float((t - r).mean()),
        "endpoint_gradient_norm_F": float(endpoint_gradient_norms[0]),
        "endpoint_gradient_norm_S": float(endpoint_gradient_norms[1]),
        "endpoint_gradient_norm_K": float(endpoint_gradient_norms[2]),
        "costate_norm_F": float(costate_norms[0]),
        "costate_norm_S": float(costate_norms[1]),
        "costate_norm_K": float(costate_norms[2]),
        "deployment_flow_state_rmse": float(
            flow_mismatch.square().mean().sqrt()
        ),
        "deployment_flow_state_l2": float(flow_mismatch.norm(dim=1).mean()),
        **mgda,
    }
    return {
        "metrics": metrics,
        "components": components,
        "geometry": geometry,
        "physical_geometry": physical_geometry,
        "contexts": expanded["contexts"],
        "sources_per_context": expanded["sources_per_context"],
    }


def _save_pmta_checkpoint(
    path,
    model,
    model_args,
    optimizer,
    args,
    *,
    epoch,
    global_update,
    validation_metrics,
    best_validation_key,
    train_metrics,
    source_generator,
    interval_generator,
    data_generator,
    source_checkpoint,
    stage1_environment_split,
    environment_split,
    validation_indices,
    baseline_validation_metrics,
    baseline_snapshot,
    include_optimizer_state,
):
    save_checkpoint(
        path,
        model,
        model_args,
        stage=PMTA_STAGE,
        stage2_epoch=int(epoch),
        stage2_global_update=int(global_update),
        optimizer_state_dict=(
            optimizer.state_dict() if include_optimizer_state else None
        ),
        resume_capable=bool(include_optimizer_state),
        pmta_config=_pmta_config_from_args(args),
        pmta_train_metrics=train_metrics,
        pmta_validation_metrics=validation_metrics,
        best_validation_key=best_validation_key,
        source_generator_state=source_generator.get_state(),
        interval_generator_state=interval_generator.get_state(),
        data_generator_state=data_generator.get_state(),
        source_checkpoint=str(source_checkpoint),
        stage1_environment_split=stage1_environment_split,
        stage2_environment_split=environment_split,
        stage2_objective_semantics=PMTA_STAGE2_SEMANTICS,
        stage2_context_semantics=DIRECT_COST_CONTEXT_SEMANTICS,
        stage2_training_protocol_semantics=(
            PMTA_TRAINING_PROTOCOL_SEMANTICS
        ),
        canonicalization_semantics=CANONICALIZATION_SEMANTICS,
        canonical_output_bounds=list(CANONICAL_OUTPUT_BOUNDS),
        canonical_output_shape=list(CANONICAL_MAP_CONFIG.map_shape),
        canonical_resolution=float(CANONICAL_MAP_CONFIG.resolution),
        mask_composition_semantics=CANONICAL_MASK_COMPOSITION_SEMANTICS,
        stability_query_frame="physical_after_decanonicalization",
        uav_survey_semantics=_uav_survey_semantics(args.mask_source),
        stage2_validation_data=str(
            Path(args.stage2_validation_data).resolve()
        ),
        stage2_validation_split=str(args.stage2_validation_split),
        fixed_validation_indices=list(validation_indices),
        direct_cost_baseline_validation_metrics=(
            baseline_validation_metrics
        ),
        direct_cost_baseline_snapshot=baseline_snapshot,
        privileged_cost_contract=privileged_cost_contract(),
        privileged_cost_semantics=PRIVILEGED_COST_SEMANTICS,
        stage2_use_mgda=True,
        stage2_optimizer="SGD",
        mgda_gradient_semantics=(
            "pmta_raw_FSK_full_parameter_exact_active_set_v1"
        ),
        mask_generation_semantics=(
            _mask_generation_semantics(args.mask_source, stage2=True)
            if args.mask_source == "uav_v3" else STAGE2_MASK_GENERATION_SEMANTICS
        ),
        mask_source=args.mask_source,
        **_pcseg_mask_metadata(args, stage2=True),
        mask_seed=args.mask_seed,
        p_mask=args.stage2_p_mask,
        stage1_p_mask=getattr(args, "p_mask", None),
        mask_noise_std=MASK_NOISE_STD,
        vehicle_radius_meters=args.vehicle_radius_meters,
        input_mask_semantics=MASK_INPUT_SEMANTICS,
        demo_target_semantics=DEMO_TARGET_SEMANTICS,
        representation_semantic_version=REPRESENTATION_SEMANTIC_VERSION,
        uses_stage1_anchor=False,
        uses_replay=False,
        uses_expert=False,
        uses_endpoint_physical_branch=False,
        uses_stage1_loss=False,
        uses_proximal_constraint=False,
        inference_uses_privileged_map=False,
        inference_uses_optimizer=False,
    )


def _write_pmta_method(
    output,
    args,
    *,
    train_envs,
    val_envs,
    environment_split,
    validation_indices,
    baseline_validation_metrics,
    history,
    train_epoch_history,
    best_validation_key,
    global_update,
    status,
):
    method = {
        "method": "path_meanflow_pmta_random_interval_candidate",
        "status": status,
        "evidence_label": "diagnostic_candidate",
        "stage1": "conditional_path_meanflow_pretraining",
        "stage2": "frozen_flow_costate_random_interval_PMTA_MGDA",
        "stage2_objective_semantics": PMTA_STAGE2_SEMANTICS,
        "stage2_context_semantics": DIRECT_COST_CONTEXT_SEMANTICS,
        "stage2_training_protocol_semantics": (
            PMTA_TRAINING_PROTOCOL_SEMANTICS
        ),
        "pmta_config": _pmta_config_from_args(args),
        "trajectory_credit": {
            "same_frozen_flow_for_xt_x0_costate": True,
            "costate": "VJP(D_xt F_frozen(t_to_0), grad_x0 C_i)",
            "time_t": "stage1_logit_normal_measure",
            "interval_r_given_t": "uniform_[0,t]",
            "importance_weight": 1.0,
            "trainable_field_input_state_is_detached": True,
        },
        "mgda": {
            "enabled": True,
            "objectives": [
                "forbidden_region",
                "stability",
                "analytic_curvature",
            ],
            "gradient_space": "shared_generator_full_parameters",
            "solver": "exact_three_objective_active_set",
            "optimizer": "plain_SGD",
        },
        "validation": {
            "sampling_point": {"t": 1.0, "r": 0.0},
            "sources_per_context": int(args.stage2_validation_sources),
            "checkpoint_selection": (
                "minimum_validation_task_cost_then_lexicographic_max("
                "Safe@1, strict_valid_rate)"
            ),
            "regression_gate_for_checkpoint_selection": False,
            "regression_metrics_are_diagnostic": True,
            "max_regression_rate": float(args.stage2_max_regression_rate),
        },
        "train_environments": train_envs,
        "validation_environments": val_envs,
        "sealed_environments": environment_split["unused"],
        "validation_unused_environments": environment_split[
            "validation_unused"
        ],
        "train_data": str(Path(args.dataFolder).resolve()),
        "validation_data": str(
            Path(args.stage2_validation_data).resolve()
        ),
        "validation_split": str(args.stage2_validation_split),
        "environment_split": environment_split,
        "fixed_validation_indices": validation_indices,
        "baseline_validation_metrics": baseline_validation_metrics,
        "uses_stage1_anchor": False,
        "uses_stage1_loss": False,
        "uses_endpoint_physical_branch": False,
        "uses_proximal_constraint": False,
        "uses_replay": False,
        "uses_expert": False,
        "inference_uses_privileged_map": False,
        "inference_uses_optimizer": False,
        "history": history,
        "train_epoch_history": train_epoch_history,
        "best_validation_key": best_validation_key,
        "global_update": int(global_update),
    }
    with open(
        output / "stage2_method.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(method, handle, indent=2, ensure_ascii=False)


def train_stage2_pmta(args, device):
    """Train Stage 2 with frozen-flow costates at random MeanFlow intervals."""
    output = Path(args.fileDir)
    output.mkdir(parents=True, exist_ok=True)

    if args.resume:
        model, model_args, checkpoint = load_model(args.resume, device)
        _require_current_mask_semantics(checkpoint)
        _require_canonicalization_semantics(checkpoint)
        _require_demo_target_semantics(checkpoint)
        _require_mask_configuration(
            checkpoint, args, p_mask=args.stage2_p_mask
        )
        _require_privileged_cost_semantics(checkpoint)
        _require_pmta_resume_protocol(checkpoint, args)
        if (
            checkpoint.get("stage2_context_semantics")
            != DIRECT_COST_CONTEXT_SEMANTICS
        ):
            raise ValueError("PMTA context semantics mismatch")
        start_epoch = int(checkpoint.get("stage2_epoch", -1)) + 1
        global_update = int(checkpoint.get("stage2_global_update", 0))
        source_checkpoint = checkpoint.get("source_checkpoint", args.resume)
    else:
        if not args.prior_checkpoint:
            raise ValueError(
                "PMTA Stage 2 requires --prior_checkpoint from Stage 1"
            )
        model, model_args, checkpoint = load_model(
            args.prior_checkpoint, device
        )
        _require_current_mask_semantics(checkpoint)
        _require_canonicalization_semantics(checkpoint)
        _require_demo_target_semantics(checkpoint)
        _require_stage2_prior_physical_config(checkpoint, args)
        start_epoch = 0
        global_update = 0
        source_checkpoint = args.prior_checkpoint
    _require_main_method_model(model)
    model.use_gradient_checkpoint = False
    model.eval()

    optimizer = _make_pmta_optimizer(model, args)
    if args.resume and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    stage1_environment_split = checkpoint.get("stage1_environment_split")
    environment_split = stage2_environment_selection(args, checkpoint)
    if args.resume and checkpoint.get(
        "stage2_environment_split"
    ) != environment_split:
        raise ValueError(
            "Stage 2 environment split differs from resumed PMTA checkpoint"
        )
    train_base_set, train_envs = make_partial_dataset(
        args.dataFolder,
        "train",
        compute_stability_map=True,
        mask_seed=args.mask_seed,
        p_mask=args.stage2_p_mask,
        mask_mode="stage2_independent",
        mask_source=args.mask_source,
        enable_extra_obstacles=getattr(args, "enable_extra_obstacles", None),
        vehicle_radius_meters=args.vehicle_radius_meters,
        environment_names=environment_split["train"],
        dynamic_mask_noise=False,
        expected_environment_count=None,
    )
    train_epoch_set = DirectCostEpochDataset(train_base_set)
    train_set = train_epoch_set
    val_set, val_envs = make_partial_dataset(
        args.stage2_validation_data,
        args.stage2_validation_split,
        compute_stability_map=True,
        mask_seed=args.mask_seed,
        p_mask=args.stage2_p_mask,
        mask_mode="stage2_independent",
        mask_source=args.mask_source,
        enable_extra_obstacles=getattr(args, "enable_extra_obstacles", None),
        vehicle_radius_meters=args.vehicle_radius_meters,
        environment_names=environment_split["validation"],
        dynamic_mask_noise=False,
        expected_environment_count=None,
        compute_stability_if_missing=True,
    )
    if args.max_contexts is not None:
        train_set = Subset(
            train_set, range(min(len(train_set), args.max_contexts))
        )
    validation_indices = fixed_validation_indices_per_environment(
        val_set,
        val_envs,
        count=int(args.stage2_validation_contexts),
        seed=args.seed + 70_000,
    )
    if args.resume and list(
        checkpoint.get("fixed_validation_indices") or []
    ) != list(validation_indices):
        raise ValueError(
            "Fixed PMTA validation conditions differ from checkpoint"
        )
    val_set = Subset(val_set, validation_indices)

    data_generator = torch.Generator().manual_seed(args.seed + 60_000)
    source_generator = torch.Generator(device=device).manual_seed(
        args.seed + 80_000
    )
    interval_generator = torch.Generator(device=device).manual_seed(
        args.seed + 81_000
    )
    if args.resume:
        if checkpoint.get("data_generator_state") is not None:
            data_generator.set_state(
                checkpoint["data_generator_state"].cpu()
            )
        if checkpoint.get("source_generator_state") is not None:
            source_generator.set_state(
                checkpoint["source_generator_state"].cpu()
            )
        if checkpoint.get("interval_generator_state") is not None:
            interval_generator.set_state(
                checkpoint["interval_generator_state"].cpu()
            )
    train_loader = DataLoader(
        train_set,
        batch_size=args.stage2_batch_size,
        shuffle=True,
        generator=data_generator,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.stage2_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    writer = _make_tensorboard_writer(
        output,
        PMTA_STAGE,
        purge_step=global_update if args.resume else 0,
    )

    history = []
    train_epoch_history = []
    if args.resume:
        baseline_snapshot = checkpoint.get("direct_cost_baseline_snapshot")
        baseline_validation_metrics = checkpoint.get(
            "direct_cost_baseline_validation_metrics"
        )
        if baseline_snapshot is None or baseline_validation_metrics is None:
            raise ValueError("PMTA resume lacks frozen paired baseline")
        validation_metrics = evaluate_direct_cost_stage2(
            model,
            val_loader,
            device,
            sources_per_context=args.stage2_validation_sources,
            seed=args.seed + 90_000,
            baseline_snapshot=baseline_snapshot,
        )
    else:
        validation_metrics, baseline_snapshot = evaluate_direct_cost_stage2(
            model,
            val_loader,
            device,
            sources_per_context=args.stage2_validation_sources,
            seed=args.seed + 90_000,
            return_snapshot=True,
        )
        baseline_validation_metrics = dict(validation_metrics)
    history.append(
        {
            "epoch": start_epoch - 1,
            "update": global_update,
            "validation": validation_metrics,
        }
    )
    print(
        "PMTA baseline "
        f"update={global_update} "
        f"Safe@1={validation_metrics['safe_at_1']:.1%} "
        f"strict={validation_metrics['strict_valid_rate']:.1%} "
        f"cost={validation_metrics['task_cost']:.5f}",
        flush=True,
    )
    _log_numeric_tree(
        writer,
        f"{PMTA_STAGE}/validation",
        validation_metrics,
        global_update,
    )
    if args.resume:
        best_key = tuple(
            checkpoint.get(
                "best_validation_key",
                _direct_cost_validation_key(
                    validation_metrics, args.stage2_max_regression_rate
                ),
            )
        )
    else:
        best_key = _direct_cost_validation_key(
            validation_metrics, args.stage2_max_regression_rate
        )
        _save_pmta_checkpoint(
            output / "stage2_best.pth",
            model,
            model_args,
            optimizer,
            args,
            epoch=-1,
            global_update=global_update,
            validation_metrics=validation_metrics,
            best_validation_key=best_key,
            train_metrics=None,
            source_generator=source_generator,
            interval_generator=interval_generator,
            data_generator=data_generator,
            source_checkpoint=source_checkpoint,
            stage1_environment_split=stage1_environment_split,
            environment_split=environment_split,
            validation_indices=validation_indices,
            baseline_validation_metrics=baseline_validation_metrics,
            baseline_snapshot=baseline_snapshot,
            include_optimizer_state=False,
        )
    _write_pmta_method(
        output,
        args,
        train_envs=train_envs,
        val_envs=val_envs,
        environment_split=environment_split,
        validation_indices=validation_indices,
        baseline_validation_metrics=baseline_validation_metrics,
        history=history,
        train_epoch_history=train_epoch_history,
        best_validation_key=best_key,
        global_update=global_update,
        status="running",
    )
    writer.flush()

    last_eval_update = global_update
    stop_training = False
    last_train_metrics = None
    for epoch in range(start_epoch, int(args.stage2_epochs)):
        train_epoch_set.set_epoch(epoch)
        cost_names = (
            "task_cost",
            "forbidden_cost",
            "stability_cost",
            "curvature_cost",
        )
        source_samples = {name: [] for name in cost_names}
        condition_samples = {name: [] for name in cost_names}
        environment_samples = {
            name: {
                environment_index: []
                for environment_index in range(len(train_envs))
            }
            for name in cost_names
        }
        epoch_sums = {}
        epoch_updates = 0
        log_every = int(args.stage2_log_every_updates)
        progress = tqdm(
            train_loader,
            desc=f"Stage 2 PMTA epoch {epoch + 1}",
            mininterval=10.0,
            miniters=log_every,
        )
        for batch in progress:
            batch = _admit_stage2_mask_batch(batch)
            if batch is None:
                continue
            if (
                args.stage2_max_updates is not None
                and global_update >= int(args.stage2_max_updates)
            ):
                stop_training = True
                break
            optimizer.zero_grad(set_to_none=True)
            update = pmta_training_update(
                model,
                batch,
                device,
                sources_per_context=args.stage2_sources_per_context,
                flow_steps=args.stage2_pmta_flow_steps,
                source_generator=source_generator,
                interval_generator=interval_generator,
            )
            metrics = update["metrics"]
            if float(args.stage2_grad_clip_norm) > 0.0:
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(args.stage2_grad_clip_norm)
                )
            else:
                squared = [
                    parameter.grad.detach().square().sum()
                    for parameter in model.parameters()
                    if parameter.grad is not None
                ]
                gradient_norm = torch.sqrt(torch.stack(squared).sum())
            if not bool(torch.isfinite(gradient_norm)):
                raise FloatingPointError(
                    f"Non-finite PMTA gradient at update {global_update + 1}"
                )
            optimizer.step()
            global_update += 1
            epoch_updates += 1

            gradient_value = float(gradient_norm.detach())
            clip_limit = float(args.stage2_grad_clip_norm)
            row = {
                **metrics,
                "gradient_norm_pre_clip": gradient_value,
                "gradient_norm_post_clip": (
                    min(gradient_value, clip_limit)
                    if clip_limit > 0.0
                    else gradient_value
                ),
                "gradient_clip_scale": (
                    min(1.0, clip_limit / max(gradient_value, 1e-12))
                    if clip_limit > 0.0
                    else 1.0
                ),
            }
            for key, value in row.items():
                if isinstance(value, (bool, int, float)):
                    writer.add_scalar(
                        f"{PMTA_STAGE}/train/{key}",
                        float(value),
                        global_update,
                    )
                    if isinstance(value, (int, float)) and not isinstance(
                        value, bool
                    ):
                        epoch_sums[key] = epoch_sums.get(key, 0.0) + float(
                            value
                        )
            writer.add_scalar(
                f"{PMTA_STAGE}/train/learning_rate",
                optimizer.param_groups[0]["lr"],
                global_update,
            )

            components = update["components"]
            context_count = int(update["contexts"])
            source_count = int(update["sources_per_context"])
            batch_environment_indices = (
                batch["env_index"].detach().cpu().reshape(-1).tolist()
            )
            component_values = {
                "task_cost": components["task_cost"],
                "forbidden_cost": components["weighted_forbidden_region"],
                "stability_cost": components["weighted_stability"],
                "curvature_cost": components["weighted_curvature"],
            }
            if len(batch_environment_indices) != context_count:
                raise RuntimeError(
                    "PMTA environment metadata does not match context count"
                )
            for name, values in component_values.items():
                values = values.detach().float().reshape(
                    context_count, source_count
                )
                source_samples[name].append(values.reshape(-1).cpu())
                conditions = values.mean(dim=1).cpu()
                condition_samples[name].append(conditions)
                for environment_index, condition_value in zip(
                    batch_environment_indices, conditions.tolist()
                ):
                    environment_samples[name][int(environment_index)].append(
                        float(condition_value)
                    )

            if global_update == 1 or global_update % log_every == 0:
                progress.set_postfix(
                    cost=f"{row['task_cost']:.4f}",
                    t=f"{row['time_t_mean']:.3f}",
                    grad=f"{gradient_value:.2f}",
                )
                print(
                    f"PMTA update={global_update} "
                    f"cost={row['task_cost']:.5f} "
                    f"t={row['time_t_mean']:.3f} "
                    f"r={row['time_r_mean']:.3f} "
                    f"grad={gradient_value:.3f} "
                    f"alpha=({row['alpha_F']:.3f},"
                    f"{row['alpha_S']:.3f},{row['alpha_K']:.3f})",
                    flush=True,
                )

            if global_update % int(args.stage2_eval_every_updates) == 0:
                validation_metrics = evaluate_direct_cost_stage2(
                    model,
                    val_loader,
                    device,
                    sources_per_context=args.stage2_validation_sources,
                    seed=args.seed + 90_000,
                    baseline_snapshot=baseline_snapshot,
                )
                last_eval_update = global_update
                history.append(
                    {
                        "epoch": epoch,
                        "update": global_update,
                        "validation": validation_metrics,
                    }
                )
                _log_numeric_tree(
                    writer,
                    f"{PMTA_STAGE}/validation",
                    validation_metrics,
                    global_update,
                )
                current_key = _direct_cost_validation_key(
                    validation_metrics, args.stage2_max_regression_rate
                )
                admissible = _direct_cost_validation_is_admissible(
                    validation_metrics, args.stage2_max_regression_rate
                )
                print(
                    f"PMTA validation update={global_update} "
                    f"Safe@1={validation_metrics['safe_at_1']:.1%} "
                    f"strict={validation_metrics['strict_valid_rate']:.1%} "
                    f"I->S={validation_metrics['invalid_to_strict_rate']:.1%} "
                    f"S->I={validation_metrics['strict_to_invalid_rate']:.1%} "
                    f"admissible={admissible} "
                    f"cost={validation_metrics['task_cost']:.5f}",
                    flush=True,
                )
                if current_key > best_key:
                    best_key = current_key
                    _save_pmta_checkpoint(
                        output / "stage2_best.pth",
                        model,
                        model_args,
                        optimizer,
                        args,
                        epoch=epoch,
                        global_update=global_update,
                        validation_metrics=validation_metrics,
                        best_validation_key=best_key,
                        train_metrics=row,
                        source_generator=source_generator,
                        interval_generator=interval_generator,
                        data_generator=data_generator,
                        source_checkpoint=source_checkpoint,
                        stage1_environment_split=stage1_environment_split,
                        environment_split=environment_split,
                        validation_indices=validation_indices,
                        baseline_validation_metrics=(
                            baseline_validation_metrics
                        ),
                        baseline_snapshot=baseline_snapshot,
                        include_optimizer_state=False,
                    )
                _write_pmta_method(
                    output,
                    args,
                    train_envs=train_envs,
                    val_envs=val_envs,
                    environment_split=environment_split,
                    validation_indices=validation_indices,
                    baseline_validation_metrics=(
                        baseline_validation_metrics
                    ),
                    history=history,
                    train_epoch_history=train_epoch_history,
                    best_validation_key=best_key,
                    global_update=global_update,
                    status="running",
                )
                writer.flush()

        if epoch_updates:
            epoch_statistics = _direct_cost_epoch_statistics(
                source_samples,
                condition_samples,
                environment_samples,
                train_envs,
            )
            last_train_metrics = {
                key: value / epoch_updates
                for key, value in epoch_sums.items()
            }
            last_train_metrics["epoch_statistics"] = epoch_statistics
            train_epoch_history.append(
                {
                    "epoch": int(epoch + 1),
                    "update": int(global_update),
                    "statistics": epoch_statistics,
                }
            )
            _log_numeric_tree(
                writer,
                f"{PMTA_STAGE}/train_epoch",
                last_train_metrics,
                epoch + 1,
            )
        if last_eval_update != global_update:
            validation_metrics = evaluate_direct_cost_stage2(
                model,
                val_loader,
                device,
                sources_per_context=args.stage2_validation_sources,
                seed=args.seed + 90_000,
                baseline_snapshot=baseline_snapshot,
            )
            last_eval_update = global_update
            history.append(
                {
                    "epoch": epoch,
                    "update": global_update,
                    "validation": validation_metrics,
                }
            )
            current_key = _direct_cost_validation_key(
                validation_metrics, args.stage2_max_regression_rate
            )
            if current_key > best_key:
                best_key = current_key
                _save_pmta_checkpoint(
                    output / "stage2_best.pth",
                    model,
                    model_args,
                    optimizer,
                    args,
                    epoch=epoch,
                    global_update=global_update,
                    validation_metrics=validation_metrics,
                    best_validation_key=best_key,
                    train_metrics=last_train_metrics,
                    source_generator=source_generator,
                    interval_generator=interval_generator,
                    data_generator=data_generator,
                    source_checkpoint=source_checkpoint,
                    stage1_environment_split=stage1_environment_split,
                    environment_split=environment_split,
                    validation_indices=validation_indices,
                    baseline_validation_metrics=baseline_validation_metrics,
                    baseline_snapshot=baseline_snapshot,
                    include_optimizer_state=False,
                )
        _save_pmta_checkpoint(
            output / "stage2_last.pth",
            model,
            model_args,
            optimizer,
            args,
            epoch=epoch,
            global_update=global_update,
            validation_metrics=validation_metrics,
            best_validation_key=best_key,
            train_metrics=last_train_metrics,
            source_generator=source_generator,
            interval_generator=interval_generator,
            data_generator=data_generator,
            source_checkpoint=source_checkpoint,
            stage1_environment_split=stage1_environment_split,
            environment_split=environment_split,
            validation_indices=validation_indices,
            baseline_validation_metrics=baseline_validation_metrics,
            baseline_snapshot=baseline_snapshot,
            include_optimizer_state=True,
        )
        writer.flush()
        if stop_training:
            break

    _write_pmta_method(
        output,
        args,
        train_envs=train_envs,
        val_envs=val_envs,
        environment_split=environment_split,
        validation_indices=validation_indices,
        baseline_validation_metrics=baseline_validation_metrics,
        history=history,
        train_epoch_history=train_epoch_history,
        best_validation_key=best_key,
        global_update=global_update,
        status=(
            "completed"
            if args.stage2_max_updates is None
            or global_update >= int(args.stage2_max_updates)
            else "stopped"
        ),
    )
    writer.close()
    return output / "stage2_last.pth"
