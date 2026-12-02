"""Frozen paired validation for Stage 2 release selection."""

import torch

from path_meanflow.config import CANONICAL_MAP_CONFIG, MAP_CONFIG, SAFETY_COST_CONFIG
from path_meanflow.inference.candidate_metrics import candidate_distribution_metrics
from path_meanflow.physics.auditor import trajectory_validity_metrics
from .stage2_mgda import stage2_forward


DIRECT_COST_PAIRED_VALIDITY_KEYS = ("strict_valid", "forbidden_region_ok", "stability_ok", "curvature_ok")


def paired_transition_metrics(current, baseline):
    """Compare exactly paired validation proposals against frozen Stage 1."""
    metrics = {}
    for key in DIRECT_COST_PAIRED_VALIDITY_KEYS:
        current_value = (
            torch.as_tensor(current[key], dtype=torch.bool).detach().cpu().reshape(-1)
        )
        baseline_value = (
            torch.as_tensor(baseline[key], dtype=torch.bool).detach().cpu().reshape(-1)
        )
        if current_value.shape != baseline_value.shape:
            raise ValueError(
                f"Paired validity shape changed for {key}: "
                f"{tuple(current_value.shape)} != {tuple(baseline_value.shape)}"
            )
        if key == "strict_valid":
            improvements = (~baseline_value) & current_value
            regressions = baseline_value & (~current_value)
            invalid_count = int((~baseline_value).sum())
            strict_count = int(baseline_value.sum())
            metrics.update(
                {
                    "invalid_to_strict_count": int(improvements.sum()),
                    "invalid_to_strict_denominator": invalid_count,
                    "invalid_to_strict_rate": float(
                        improvements.float().sum() / max(invalid_count, 1)
                    ),
                    "strict_to_invalid_count": int(regressions.sum()),
                    "strict_to_invalid_denominator": strict_count,
                    "strict_to_invalid_rate": float(
                        regressions.float().sum() / max(strict_count, 1)
                    ),
                }
            )
            continue
        prefix = key.removesuffix("_ok").removesuffix("_region")
        regressions = baseline_value & (~current_value)
        improvements = (~baseline_value) & current_value
        passed_count = int(baseline_value.sum())
        failed_count = int((~baseline_value).sum())
        metrics.update(
            {
                f"{prefix}_regression_count": int(regressions.sum()),
                f"{prefix}_regression_denominator": passed_count,
                f"{prefix}_regression_rate": float(
                    regressions.float().sum() / max(passed_count, 1)
                ),
                f"{prefix}_improvement_count": int(improvements.sum()),
                f"{prefix}_improvement_denominator": failed_count,
                f"{prefix}_improvement_rate": float(
                    improvements.float().sum() / max(failed_count, 1)
                ),
            }
        )
    return metrics


@torch.no_grad()
def validate_stage2(
    model,
    loader,
    device,
    *,
    sources_per_context,
    seed,
    baseline_snapshot=None,
    return_snapshot=False,
    curvature_limit=None,
):
    """Evaluate fixed validation contexts/sources and paired regressions."""
    was_training = model.training
    model.eval()
    source_generator = torch.Generator(device=device).manual_seed(int(seed))
    sums = {
        "task_cost": 0.0,
        "weighted_forbidden_region": 0.0,
        "weighted_stability": 0.0,
        "weighted_curvature": 0.0,
        "violation_max_normalized": 0.0,
        "violation_integral_normalized_m": 0.0,
        "strict_valid": 0.0,
        "forbidden_region_ok": 0.0,
        "stability_ok": 0.0,
        "curvature_ok": 0.0,
        "endpoint_yaw_ok": 0.0,
    }
    trajectory_count = 0
    condition_count = 0
    safe_at_1_count = 0.0
    safe_at_k_count = 0.0
    pairwise_distance_sum = 0.0
    effective_rank_sum = 0.0
    snapshot_chunks = {key: [] for key in DIRECT_COST_PAIRED_VALIDITY_KEYS}
    dual_cap_sums = {label: dict(curvature=0., joint=0., safe_at_1=0.) for label in ('1p6','2p1')}
    try:
        for batch in loader:
            output = stage2_forward(
                model,
                batch,
                device,
                sources_per_context=sources_per_context,
                source_generator=source_generator,
                curvature_limit=curvature_limit,
            )
            validity = trajectory_validity_metrics(
                output["physical_geometry"]["position"],
                output["cost_map"],
                MAP_CONFIG.cost_map_info(),
                analytic_yaw=output["physical_geometry"]["yaw"],
                analytic_curvature=output["physical_geometry"]["curvature"],
                analytic_curvature_audit=output["curvature_audit"],
                mask=output["mask"],
                signed_mask_distance_map=output["signed_mask_distance"],
                mask_trajectory=output["geometry"]["position"],
                mask_map_info=CANONICAL_MAP_CONFIG.cost_map_info(),
                start_pose=output["physical_start_pose"],
                goal_pose=output["physical_goal_pose"],
                condition_ids=output["condition_ids"],
                curvature_limit=output['curvature_limit'],
            )
            components = output["components"]
            count = output["task_cost"].numel()
            contexts = output["contexts"]
            repeats = output["sources_per_context"]
            base_valid = (validity['finite_ok'] & validity['forbidden_region_ok']
                & validity['stability_ok'] & validity['endpoint_yaw_ok'])
            maximum = output['curvature_audit'].abs().amax(dim=1)
            for limit,label in ((1.6,'1p6'),(2.1,'2p1')):
                cap_ok = torch.isfinite(maximum) & (torch.relu(maximum-limit) <= SAFETY_COST_CONFIG.hard_constraint_epsilon)
                joint_ok = base_valid & cap_ok
                dual_cap_sums[label]['curvature'] += float(cap_ok.float().sum())
                dual_cap_sums[label]['joint'] += float(joint_ok.float().sum())
                dual_cap_sums[label]['safe_at_1'] += float(joint_ok.reshape(contexts,repeats)[:,0].float().sum())
            strict = validity["strict_valid"].reshape(contexts, repeats)
            safe_at_1_count += float(strict[:, 0].float().sum())
            safe_at_k_count += float(strict.any(dim=1).float().sum())
            condition_count += contexts
            trajectory_count += count
            positions = output["geometry"]["position"].reshape(
                contexts,
                repeats,
                output["geometry"]["position"].shape[-2],
                2,
            )
            source_metrics = candidate_distribution_metrics(positions)
            pairwise_distance_sum += (
                source_metrics["pairwise_path_distance_m"] * contexts
            )
            effective_rank_sum += (
                source_metrics["covariance_effective_rank"] * contexts
            )
            for key in (
                "task_cost",
                "weighted_forbidden_region",
                "weighted_stability",
                "weighted_curvature",
            ):
                sums[key] += float(components[key].sum())
            for key in (
                "violation_max_normalized",
                "violation_integral_normalized_m",
                "strict_valid",
                "forbidden_region_ok",
                "stability_ok",
                "curvature_ok",
                "endpoint_yaw_ok",
            ):
                sums[key] += float(validity[key].float().sum())
            for key in DIRECT_COST_PAIRED_VALIDITY_KEYS:
                snapshot_chunks[key].append(validity[key].detach().cpu().bool())
    finally:
        model.train(was_training)

    if trajectory_count == 0 or condition_count == 0:
        raise RuntimeError("Direct-cost validation loader produced no samples")
    snapshot = {
        key: torch.cat(chunks, dim=0)
        for key, chunks in snapshot_chunks.items()
    }
    comparison = snapshot if baseline_snapshot is None else baseline_snapshot
    denominator = float(trajectory_count)
    metrics = {
        "conditions": int(condition_count),
        "sources_per_context": int(sources_per_context),
        "nfe": 1,
        "task_cost": sums["task_cost"] / denominator,
        "forbidden_cost": (
            sums["weighted_forbidden_region"] / denominator
        ),
        "stability_cost": sums["weighted_stability"] / denominator,
        "curvature_cost": sums["weighted_curvature"] / denominator,
        "violation_max_normalized": (
            sums["violation_max_normalized"] / denominator
        ),
        "violation_integral_normalized_m": (
            sums["violation_integral_normalized_m"] / denominator
        ),
        "strict_valid_rate": sums["strict_valid"] / denominator,
        "safe_at_1": safe_at_1_count / float(condition_count),
        "safe_at_k": safe_at_k_count / float(condition_count),
        "forbidden_ok_rate": (
            sums["forbidden_region_ok"] / denominator
        ),
        "stability_ok_rate": sums["stability_ok"] / denominator,
        "curvature_ok_rate": sums["curvature_ok"] / denominator,
        "yaw_ok_rate": sums["endpoint_yaw_ok"] / denominator,
        "pairwise_path_distance_m": (
            pairwise_distance_sum / float(condition_count)
        ),
        "covariance_effective_rank": (
            effective_rank_sum / float(condition_count)
        ),
    }
    metrics.update(paired_transition_metrics(snapshot, comparison))
    metrics['training_curvature_limit'] = float(SAFETY_COST_CONFIG.curvature_limit if curvature_limit is None else curvature_limit)
    for label, values in dual_cap_sums.items():
        metrics['analytic_curvature_ok_rate_'+label] = values['curvature']/denominator
        metrics['analytic_joint_ok_rate_'+label] = values['joint']/denominator
        metrics['analytic_safe_at_1_'+label] = values['safe_at_1']/float(condition_count)
    if return_snapshot:
        return metrics, snapshot
    return metrics


def validation_is_admissible(metrics, max_regression_rate=0.05):
    """Require paired Stage 1 validity preservation for best-checkpoint selection."""
    regression_keys = (
        "strict_to_invalid_rate",
        "forbidden_regression_rate",
        "stability_regression_rate",
        "curvature_regression_rate",
    )
    return all(
        float(metrics.get(key, 0.0)) <= float(max_regression_rate)
        for key in regression_keys
    )


def validation_key(metrics, max_regression_rate=0.05):
    """Rank checkpoints by lower validation task cost, then safety diagnostics."""
    return (
        -float(metrics["task_cost"]),
        float(metrics["safe_at_1"]),
        float(metrics["strict_valid_rate"]),
    )
