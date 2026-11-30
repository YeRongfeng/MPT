"""Bounded CPU endpoint-physics/MGDA preflight, with zero optimizer steps."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset

from dataLoader_dit import UnevenPathDataLoader
from dit.Models import PathMeanFlowTransformer
from geometry.scout_cost import scout_cost_contract
from map_config import CANONICAL_MAP_CONFIG, discover_environments
from posterior_pipeline import _direct_cost_forward, _direct_cost_mgda_update, evaluate_direct_cost_stage2


def check(data_root):
    torch.manual_seed(20261019)
    torch.set_num_threads(2)
    split = Path(data_root)/'train'
    dataset = UnevenPathDataLoader(
        discover_environments(split), str(split), data_protocol='scout',
        encode_path_coordinates=True, compute_stability_map=True,
        use_precomputed_stability=True, include_mask=True, partial_observation=True,
        mask_mode='stage2_independent', mask_source='uav', p_mask=.5,
        mask_seed=20261019, dynamic_mask_noise=False,
    )
    # No checkpoint or final/validation data is loaded. One synthetic context.
    loader = DataLoader(Subset(dataset, [0]), batch_size=1, shuffle=False)
    batch = next(iter(loader))
    if 'cost_map' in batch or 'scout_env_path' not in batch:
        raise AssertionError('Scout endpoint branch must not use a legacy yaw-ESDF')
    model = PathMeanFlowTransformer(n_layers=1, n_heads=4, d_model=64, d_inner=128,
                                   dropout=0., map_channels=4, use_radial_output=False,
                                   coordinate_scale=CANONICAL_MAP_CONFIG.half_extent).cpu().eval()
    started = time.monotonic()
    output = _direct_cost_forward(model, batch, torch.device('cpu'), sources_per_context=1,
                                  source_generator=torch.Generator().manual_seed(20261019))
    forward_seconds = time.monotonic()-started
    components = {key: float(value.detach().mean()) for key, value in output['components'].items()}
    if not all(torch.isfinite(value).all() for value in output['components'].values()):
        raise AssertionError('Non-finite Scout endpoint cost')
    initial_validity = {key: value.detach().cpu().tolist() for key, value in output['scout_validity'].items()}
    started = time.monotonic()
    mgda = _direct_cost_mgda_update(model, output, torch.device('cpu'))
    backward_seconds = time.monotonic()-started
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise AssertionError('Non-finite or missing MGDA combined gradients')
    gradient_norm = float(torch.stack([g.square().sum() for g in gradients]).sum().sqrt())
    if any(components[key] > 0 for key in ('forbidden_region', 'stability', 'curvature')) and gradient_norm == 0:
        raise AssertionError('A satisfied objective suppressed all violating gradients')
    del output
    model.zero_grad(set_to_none=True)
    evaluation = evaluate_direct_cost_stage2(model, loader, torch.device('cpu'),
                                            sources_per_context=1, seed=20261019)
    return {'evidence_label': 'synthetic_train_cpu_scout_endpoint_preflight_not_training_or_validation',
            'data_root': str(Path(data_root).resolve()), 'contexts': 1, 'sources': 1,
            'model': {'n_layers': 1, 'd_model': 64, 'n_heads': 4},
            'cost_contract': scout_cost_contract(), 'components': components,
            'initial_validity': initial_validity, 'mgda': mgda,
            'gradient_tensors': len(gradients), 'combined_gradient_norm': gradient_norm,
            'all_gradients_finite': True, 'forward_seconds_diagnostic': forward_seconds,
            'backward_seconds_diagnostic': backward_seconds, 'evaluation': evaluation,
            'optimizer_steps': 0, 'gpu_used': False, 'full_dataset_ready': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir/'stage2_preflight.json'
    if output.exists():
        parser.error('Use a fresh output directory; previous diagnostics are preserved')
    result = check(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
