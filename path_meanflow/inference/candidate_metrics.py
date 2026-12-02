"""Statistics over multiple paths for the same planning context."""

import torch


def candidate_distribution_metrics(positions):
    """Measure source-conditioned path spread without changing validation."""
    contexts, sources, points, _ = positions.shape
    if sources < 2:
        return {
            "pairwise_path_distance_m": 0.0,
            "covariance_effective_rank": 0.0,
        }
    difference = positions[:, :, None] - positions[:, None, :]
    distance = torch.linalg.vector_norm(difference, dim=-1).mean(dim=-1)
    upper = torch.triu_indices(sources, sources, offset=1, device=positions.device)
    pairwise = distance[:, upper[0], upper[1]].mean(dim=1)
    effective_ranks = []
    for condition in range(contexts):
        samples = positions[condition].reshape(sources, points * 2)
        centered = samples - samples.mean(dim=0, keepdim=True)
        singular = torch.linalg.svdvals(centered)
        eigenvalues = singular.square()
        total = eigenvalues.sum()
        if float(total) <= 1e-20:
            effective_ranks.append(torch.zeros((), device=positions.device))
            continue
        probability = eigenvalues / total
        probability = probability[probability > 0]
        effective_ranks.append(torch.exp(-(probability * probability.log()).sum()))
    return {
        "pairwise_path_distance_m": float(pairwise.mean()),
        "covariance_effective_rank": float(torch.stack(effective_ranks).mean()),
    }
