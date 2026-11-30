"""CPU Stage-1 data/loss/backward preflight; never performs an optimizer step.

Reads only the requested train or validation split. Does not create training
data, checkpoints, a Gazebo process or a new training run.
"""
import argparse
import json
from pathlib import Path
import pickle

import torch
from torch.utils.data import DataLoader

from dataLoader_dit import UnevenPathDataLoader
from dit.Models import PathMeanFlowTransformer
from geometry.canonicalization import canonicalize_trajectory
from geometry.scout_training import scout_stage1_training_contract, evaluate_scout_controls, generator_representation_points
from boundary_constrained_path import FirstOrderBoundaryConstrainedBSpline
from map_config import CANONICAL_MAP_CONFIG, discover_environments
from posterior_pipeline import prior_transport_loss, noise_invariance_diagnostics


def check(data_root, *, split='train', max_samples=2):
    torch.manual_seed(20261019)
    torch.set_num_threads(2)
    root = Path(data_root)/split
    environments = discover_environments(root)
    dataset = UnevenPathDataLoader(
        environments, str(root), data_protocol='scout', encode_path_coordinates=True,
        partial_observation=True, include_mask=True, mask_source='uav', p_mask=.5,
        mask_seed=20261019, dynamic_mask_noise=False,
    )
    samples = []
    for index in range(min(len(dataset), max_samples)):
        item = dataset.get_item(index, return_mask_metadata=True)
        env_index, path_index = dataset.indexDict[index]
        path_file = root/dataset.env_list[env_index]/f'path_{path_index}.p'
        with path_file.open('rb') as handle:
            saved = pickle.load(handle)
        source_rep = FirstOrderBoundaryConstrainedBSpline(dense_points=generator_representation_points(saved))
        source_controls = source_rep.decode_control_points(
            torch.from_numpy(saved['path_coordinates']), item['physical_start_pose'], item['physical_goal_pose'])
        target_controls = dataset._path_representation.decode_control_points(
            item['path_coordinates'], item['physical_start_pose'], item['physical_goal_pose'])
        control_error = float((source_controls-target_controls).abs().max())
        if control_error > 2e-5:
            raise AssertionError('Stored admitted control polygon changed during basis transfer')
        geometry = evaluate_scout_controls(source_controls)
        expected = canonicalize_trajectory(
            geometry['position'][0], item['physical_start_pose'], item['physical_goal_pose'])
        transform_error = float((expected-item['dense_target_trajectory']).abs().max())
        if transform_error > 1e-4 or not bool(item['demo_mask_valid']):
            raise AssertionError('Canonical target transform or full demonstration mask failed')
        samples.append({
            'path': str(path_file), 'map_shape': list(item['map'].shape),
            'state_shape': list(item['path_coordinates'].shape), 'target_controls_preserved': True,
            'control_transfer_max_error_m': control_error,
            'source_quadrature_points': generator_representation_points(saved),
            'canonical_se2_max_error_m': transform_error,
            'max_target_curvature_m_inv': float(item['trajectory_state_fit_max_curvature']),
            'curvature_limit_m_inv': float(item['curvature_limit']),
            'demo_mask_valid': True, 'mask_allowed_fraction': float(item['mask'].mean()),
        })
    batch = next(iter(DataLoader(dataset, batch_size=len(samples), shuffle=False)))
    # Small instance of the production architecture, not a training experiment.
    model = PathMeanFlowTransformer(
        n_layers=1, n_heads=4, d_model=64, d_inner=128, dropout=0.,
        coordinate_scale=CANONICAL_MAP_CONFIG.half_extent,
        map_channels=4, use_radial_output=False,
    ).cpu()
    loss, terms = prior_transport_loss(
        model, batch, torch.device('cpu'), endpoint_curvature_weight=.1)
    if not bool(torch.isfinite(loss)):
        raise AssertionError('Stage-1 preflight loss is not finite')
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise AssertionError('Stage-1 preflight gradients are missing or non-finite')
    noise = noise_invariance_diagnostics(model, dataset, torch.device('cpu'),
                                        max_contexts=1, noise_draws=2, seed=20261019)
    if 'strict_valid_change_rate' in noise or 'curvature_valid_change_rate' not in noise:
        raise AssertionError('Scout diagnostics incorrectly claim legacy physical validity')
    return {
        'evidence_label': 'scout_stage1_synthetic_or_development_cpu_preflight_not_training',
        'data_root': str(Path(data_root).resolve()), 'split': split,
        'training_data_contract': scout_stage1_training_contract(),
        'samples': samples, 'loss': float(loss.detach()),
        'diagnostic_model': {'n_layers': 1, 'd_model': 64, 'n_heads': 4},
        'diagnostic_endpoint_curvature_weight': .1,
        'loss_terms': {key: float(value) for key, value in terms.items()},
        'all_gradients_finite': True, 'gradient_tensors': len(gradients),
        'noise_diagnostic': noise, 'optimizer_steps': 0, 'gpu_used': False,
        'full_dataset_ready': False, 'stage2_execution_safety_verified': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val'), default='train')
    parser.add_argument('--max-samples', type=int, default=2)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.max_samples <= 0:
        parser.error('--max-samples must be positive')
    report = args.output_dir/'preflight.json'
    if report.exists():
        parser.error('Use a new output directory; previous preflight reports are preserved')
    result = check(args.data_root, split=args.split, max_samples=args.max_samples)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
