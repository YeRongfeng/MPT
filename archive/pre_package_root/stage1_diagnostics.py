"""Fixed training-only probes of map use and endpoint fitting; no loss terms."""
import numpy as np
import torch
from torch.utils.data import Subset, default_collate

from geometry.constrained_training import RejectedTarget


def make_fixed_training_probe(dataset, *, seed, max_contexts=8):
    if isinstance(dataset, Subset):
        base, indices = dataset.dataset, dataset.indices
    else:
        base, indices = dataset, range(len(dataset))
    by_environment = {}
    for index in indices:
        by_environment.setdefault(base.indexDict[index][0], []).append(index)
    environments = sorted(by_environment)
    selected = np.linspace(0, len(environments)-1,
                           min(max_contexts, len(environments)), dtype=int)
    tasks, items = [], []
    for position in selected:
        environment = environments[position]
        for index in by_environment[environment]:
            item = base.get_item(index, mask_variant=0, noise_seed=int(seed)+int(index))
            if isinstance(item, RejectedTarget):
                continue
            tasks.append(dict(environment=base.env_list[environment],
                path_id=int(base.indexDict[index][1]), noise_seed=int(seed)+int(index)))
            items.append({key: item[key] for key in
                ['map', 'start_pose', 'goal_pose', 'path_coordinates']})
            break
    if not items:
        raise ValueError('No admitted targets for fixed Stage-1 training probe')
    return dict(batch=default_collate(items), tasks=tasks, source_seed=int(seed),
                sources_per_context=8, split='train', evidence_label='fixed_train_diagnostic')


@torch.no_grad()
def evaluate_fixed_training_probe(model, probe, device):
    from posterior_pipeline import normalize_poses
    batch = probe['batch']
    count, repeats = len(batch['map']), probe['sources_per_context']
    generator = torch.Generator(device=device).manual_seed(probe['source_seed'])
    sources = torch.randn(count, repeats, model.num_edges, 2,
                          device=device, generator=generator)
    swapped_maps = batch['map'].roll(1, 0)
    errors, changes, coordinate_errors, peaks, finite = [], [], [], [], []
    visible_normal_changes = []
    was_training = model.training
    model.eval()
    try:
        for begin in range(0, count, 4):
            end = min(begin+4, count)
            image = batch['map'][begin:end].to(device).repeat_interleave(repeats, 0)
            swapped = swapped_maps[begin:end].to(device).repeat_interleave(repeats, 0)
            start, goal = normalize_poses(batch['start_pose'][begin:end],
                batch['goal_pose'][begin:end], model.coordinate_scale, device)
            start, goal = start.repeat_interleave(repeats, 0), goal.repeat_interleave(repeats, 0)
            source = sources[begin:end].flatten(0, 1)
            one, zero = torch.ones(len(source),device=device), torch.zeros(len(source),device=device)
            state = model(image, source, one, zero, start, goal)
            changed = model(swapped, source, one, zero, start, goal)
            target = batch['path_coordinates'][begin:end].to(device).repeat_interleave(repeats, 0)
            position = model.evaluate_trajectory_state(state, start, goal)['position']
            target_position = model.evaluate_trajectory_state(target, start, goal)['position']
            changed_position = model.evaluate_trajectory_state(changed, start, goal)['position']
            errors.append((position-target_position).square().sum(-1).mean(-1).cpu())
            changes.append((position-changed_position).square().sum(-1).mean(-1).sqrt().cpu())
            # Keep the vehicle mask, hidden fill, poses and trajectory noise identical.
            flat_image = image.clone()
            up = image.new_tensor([0., 0., 1.]).view(1, 3, 1, 1)
            flat_image[:, :3] = torch.where(image[:, 3:4] > 0.5, up, image[:, :3])
            flat_state = model(flat_image, source, one, zero, start, goal)
            flat_position = model.evaluate_trajectory_state(flat_state, start, goal)['position']
            visible_normal_changes.append((position-flat_position).square().sum(-1).mean(-1).sqrt().cpu())
            coordinate_errors.append((state-target).square().flatten(1).mean(1).cpu())
            peaks.append(model.audit_trajectory_state_curvature(state,start,goal).amax(1).cpu())
            finite.append(torch.isfinite(state).flatten(1).all(1).cpu())
        peak = torch.cat(peaks)
        finite = torch.cat(finite)
        return dict(conditions=count, candidates=count*repeats,
            sources_per_context=repeats, source_seed=probe['source_seed'], split='train',
            map_comparison_conditions=count if count>1 else 0,
            coordinate_mse=float(torch.cat(coordinate_errors).mean()),
            position_rmse_m=float(torch.cat(errors).mean().sqrt()),
            map_swap_mean_path_rmse_m=float(torch.cat(changes).mean()),
            visible_normal_flatten_mean_path_rmse_m=float(torch.cat(visible_normal_changes).mean()),
            curvature_ok_rate_1p6=float(((peak<=1.600001)&finite).float().mean()),
            curvature_ok_rate_2p1=float(((peak<=2.100001)&finite).float().mean()),
            generation_finite_rate=float(finite.float().mean()))
    finally:
        model.train(was_training)
