"""Small exact MGDA utilities shared by development and training code."""

from __future__ import annotations

import math
from typing import Any

import torch


OBJECTIVE_NAMES = ("F", "S", "K")


def _as_square_symmetric_gram(gram: torch.Tensor) -> torch.Tensor:
    gram = torch.as_tensor(gram, dtype=torch.float64, device="cpu")
    if gram.shape != (3, 3):
        raise ValueError(
            f"MGDA Gram matrix must have shape (3,3), got {gram.shape}"
        )
    if not bool(torch.isfinite(gram).all()):
        raise FloatingPointError("MGDA Gram matrix contains NaN or Inf")
    return (gram + gram.T) * 0.5


def _candidate_from_alpha(
    gram: torch.Tensor,
    alpha: torch.Tensor,
    *,
    label: str,
    support: tuple[int, ...],
    feasibility_tol: float,
):
    alpha = torch.as_tensor(alpha, dtype=torch.float64, device="cpu").reshape(3)
    if not bool(torch.isfinite(alpha).all()):
        return None
    if abs(float(alpha.sum()) - 1.0) > feasibility_tol:
        return None
    if float(alpha.min()) < -feasibility_tol:
        return None
    alpha = alpha.clamp_min(0.0)
    total = float(alpha.sum())
    if total <= 0.0:
        return None
    alpha = alpha / total
    objective = torch.dot(alpha, gram @ alpha)
    return {
        "alpha": alpha,
        "objective": float(objective),
        "label": label,
        "support": support,
    }


def solve_mgda_active_set(
    gram: torch.Tensor,
    *,
    feasibility_tol: float = 1e-8,
    degeneracy_tol: float = 1e-14,
    active_objectives=None,
) -> dict[str, Any]:
    """Solve the three-objective MGDA simplex problem by active sets."""
    gram = _as_square_symmetric_gram(gram)
    if feasibility_tol <= 0.0 or degeneracy_tol <= 0.0:
        raise ValueError("MGDA tolerances must be positive")
    allowed = set(range(3)) if active_objectives is None else set(active_objectives)
    if not allowed.issubset(range(3)):
        raise ValueError('Active MGDA objective indices must be 0, 1 or 2')
    if not allowed:
        return {'alpha': torch.zeros(3, dtype=torch.float64), 'objective': 0.,
                'label': 'no_responsive_violations', 'support': (), 'candidate_count': 0, 'candidates': []}

    candidates = []
    ones = torch.ones(3, dtype=torch.float64)
    kkt = torch.zeros((4, 4), dtype=torch.float64)
    kkt[:3, :3] = gram
    kkt[:3, 3] = ones
    kkt[3, :3] = ones
    rhs = torch.zeros(4, dtype=torch.float64)
    rhs[3] = 1.0
    try:
        kkt_solution = torch.linalg.solve(kkt, rhs)
    except RuntimeError:
        kkt_solution = torch.linalg.lstsq(kkt, rhs).solution
    residual = torch.linalg.vector_norm(kkt @ kkt_solution - rhs)
    if float(residual) <= feasibility_tol * max(1.0, float(rhs.norm())):
        candidate = _candidate_from_alpha(
            gram,
            kkt_solution[:3],
            label="interior",
            support=(0, 1, 2),
            feasibility_tol=feasibility_tol,
        )
        if candidate is not None:
            candidates.append(candidate)

    # On an edge with alpha_i=t and alpha_j=1-t:
    # t=(H_jj-H_ij)/(H_ii-2H_ij+H_jj).
    for i, j in ((0, 1), (0, 2), (1, 2)):
        denominator = float(gram[i, i] - 2.0 * gram[i, j] + gram[j, j])
        scale = max(
            1.0,
            abs(float(gram[i, i])),
            abs(float(gram[i, j])),
            abs(float(gram[j, j])),
        )
        if denominator <= degeneracy_tol * scale:
            coefficient_i = 0.5
        else:
            coefficient_i = float(gram[j, j] - gram[i, j]) / denominator
        coefficient_j = 1.0 - coefficient_i
        alpha = torch.zeros(3, dtype=torch.float64)
        alpha[i] = coefficient_i
        alpha[j] = coefficient_j
        candidate = _candidate_from_alpha(
            gram,
            alpha,
            label=f"{OBJECTIVE_NAMES[i]}-{OBJECTIVE_NAMES[j]}",
            support=(i, j),
            feasibility_tol=feasibility_tol,
        )
        if candidate is not None:
            candidates.append(candidate)

    # Vertices cover edge minimizers outside [0, 1].
    for index, name in enumerate(OBJECTIVE_NAMES):
        alpha = torch.zeros(3, dtype=torch.float64)
        alpha[index] = 1.0
        candidate = _candidate_from_alpha(
            gram,
            alpha,
            label=name,
            support=(index,),
            feasibility_tol=feasibility_tol,
        )
        if candidate is not None:
            candidates.append(candidate)

    candidates = [candidate for candidate in candidates if set(candidate['support']).issubset(allowed)]
    if not candidates:
        raise FloatingPointError(
            "MGDA active-set enumeration produced no feasible candidate"
        )
    selected = min(candidates, key=lambda item: item["objective"])
    alpha = selected["alpha"]
    if selected["label"] == "interior" and float(alpha.min()) <= feasibility_tol:
        active = [
            OBJECTIVE_NAMES[index]
            for index, coefficient in enumerate(alpha.tolist())
            if coefficient > feasibility_tol
        ]
        selected_label = "-".join(active) if active else selected["label"]
    else:
        selected_label = selected["label"]
    return {
        "alpha": alpha,
        "objective": float(selected["objective"]),
        "label": selected_label,
        "support": selected["support"],
        "candidate_count": len(candidates),
        "candidates": [
            {
                "label": item["label"],
                "objective": item["objective"],
                "alpha": item["alpha"],
            }
            for item in candidates
        ],
    }

OBJECTIVES = (
    ("F", "forbidden_region"),
    ("S", "stability"),
    ("K", "curvature"),
)


def combine_parameter_gradients(
    model,
    output_batch,
    device,
):
    """Combine F/S/K parameter gradients in unit-gradient coordinates."""
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not parameters:
        raise ValueError("Stage 2 MGDA requires trainable model parameters")

    losses = [
        output_batch["components"][component].mean()
        for _, component in OBJECTIVES
    ]
    if not all(bool(torch.isfinite(loss)) for loss in losses):
        raise FloatingPointError("Non-finite raw Stage 2 MGDA objective")

    if not any(loss.requires_grad for loss in losses):
        raise RuntimeError("Stage 2 physical objectives are detached from the generator")

    gradient_tuples = []
    for index, loss in enumerate(losses):
        if not loss.requires_grad:
            gradient_tuples.append((None,) * len(parameters))
            continue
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
            value = torch.zeros((), dtype=torch.float64, device=device)
            for first, second in zip(
                gradient_tuples[first_index],
                gradient_tuples[second_index],
            ):
                if first is not None and second is not None:
                    value = value + (
                        first.detach().double() * second.detach().double()
                    ).sum().double()
            scalar = float(value.detach().cpu())
            gram[first_index, second_index] = scalar
            gram[second_index, first_index] = scalar

    if not torch.isfinite(gram).all():
        raise FloatingPointError("Non-finite Stage 2 MGDA gradient")
    raw_norms = gram.diag().sqrt()
    active = [i for i in range(len(losses)) if raw_norms[i] > 1e-12]
    inverse_norms = torch.zeros_like(raw_norms)
    inverse_norms[active] = raw_norms[active].reciprocal()
    # D^-1 G D^-1 represents unit gradients without another model-sized allocation.
    solver_gram = inverse_norms[:, None] * gram * inverse_norms[None, :]
    solution = solve_mgda_active_set(solver_gram, active_objectives=active)
    alpha = solution["alpha"]
    alpha_values = [float(value) for value in alpha.tolist()]
    coefficients = alpha * inverse_norms
    gradient_weights = coefficients.tolist()
    with torch.no_grad():
        for parameter, component_gradients in zip(
            parameters,
            zip(*gradient_tuples),
        ):
            combined = None
            for coefficient, gradient in zip(
                gradient_weights,
                component_gradients,
            ):
                if gradient is None or coefficient == 0.0:
                    continue
                contribution = gradient.detach() * coefficient
                combined = (
                    contribution
                    if combined is None
                    else combined + contribution
                )
            if not active:
                combined = torch.zeros_like(parameter)
            parameter.grad = combined

    dots = gram @ coefficients
    mgda_norm = math.sqrt(max(float(solution["objective"]), 0.0))
    return {
        "alpha_F": alpha_values[0],
        "alpha_S": alpha_values[1],
        "alpha_K": alpha_values[2],
        "combined_norm": mgda_norm,
        "active_set": solution["label"],
        "common_descent": bool(active) and all(float(dots[i]) > 0.0 for i in active),
        **{f"raw_grad_norm_{name}": float(norm)
           for (name, _), norm in zip(OBJECTIVES, raw_norms)},
    }
