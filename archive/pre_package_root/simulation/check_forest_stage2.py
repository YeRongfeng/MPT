"""Check all new stability caches and the real endpoint-cost MGDA backward."""
import argparse
import json
from pathlib import Path
import shlex
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import default_collate

from dataLoader_dit import stability_cache_is_compatible, stability_source_map_sha256
from map_config import MAP_CONFIG, MAP_YAW_BINS, SAFETY_COST_CONFIG
from posterior_pipeline import (load_model, make_partial_dataset, stage2_environment_selection,
    _require_stage2_prior_physical_config, _direct_cost_forward, _direct_cost_mgda_update)
from posterior_pipeline import _require_stage2_initial_target_semantics
from grad_optimizer import privileged_cost_contract
from train_flow import build_parser, validate_args


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'simulation/diagnostics/forest_stage2_20261021'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch-script', type=Path, default=ROOT/'scripts/run_forest_stage2_20261021.sh')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    cli = parser.parse_args()
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    script = cli.launch_script.read_text()
    args = build_parser().parse_args(shlex.split(script.split('train_flow.py',1)[1].replace('\\\n',' ')))
    validate_args(args)
    cache_rows = []
    for split in ('train','val'):
        uniform = 0
        environments = sorted((ROOT/args.dataFolder/split).glob('env*'))
        assert len(environments)==100
        for env in environments:
            with np.load(env/'stability_map.npz') as cache:
                assert stability_cache_is_compatible(cache,map_shape=MAP_CONFIG.map_shape,
                    resolution=MAP_CONFIG.resolution,yaw_bins=MAP_YAW_BINS,
                    yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight,
                    source_map_sha256=stability_source_map_sha256(env/'map.p')),env
                assert np.isfinite(cache['cost_map']).all(),env
                assert np.isin(cache['yaw_stability'],[0.,1.]).all(),env
                uniform += int(np.all(cache['yaw_stability']==1.))
        cache_rows.append({'split':split,'verified':len(environments),'uniform_fully_stable_maps':uniform})
    assert torch.cuda.is_available()
    model,_,checkpoint = load_model(args.prior_checkpoint,'cuda')
    _require_stage2_initial_target_semantics(checkpoint)
    _require_stage2_prior_physical_config(checkpoint,args)
    split = stage2_environment_selection(args,checkpoint)
    datasets = {}
    with patch('dataLoader_dit.compute_map_yaw_bins',side_effect=AssertionError('Online stability computation was invoked')), \
         patch('dataLoader_dit.generate_sdf_from_yaw_stability',side_effect=AssertionError('Online SDF computation was invoked')):
        for phase in ('train','val'):
            datasets[phase],_ = make_partial_dataset(args.dataFolder,phase,
                compute_stability_map=True,compute_stability_if_missing=False,
                mask_seed=args.mask_seed,p_mask=args.stage2_p_mask,mask_mode='stage2_independent',
                mask_source=args.mask_source,environment_names=split['train' if phase=='train' else 'validation'],
                expected_environment_count=None)
        batch = default_collate([datasets['train'].get_item(index,mask_variant=1)
                                 for index in (0,100,5000,9900)])
        datasets['val'][0]
        model.eval()
        model.use_gradient_checkpoint = False
        generator = torch.Generator(device='cuda').manual_seed(args.seed+80000)
        torch.cuda.reset_peak_memory_stats()
        output = _direct_cost_forward(model,batch,'cuda',
            sources_per_context=args.stage2_sources_per_context,source_generator=generator)
        assert bool(torch.isfinite(output['task_cost']).all())
        details = _direct_cost_mgda_update(model,output,'cuda')
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
    result = {'verified_caches':cache_rows,'online_stability_or_sdf_calls':0,
        'source_checkpoint':args.prior_checkpoint,'stage2_environment_split':split,
        'safety_cost_config':SAFETY_COST_CONFIG.to_dict(),'privileged_cost_contract':privileged_cost_contract(),
        'objective':args.stage2_objective,'context_batch_size':args.stage2_batch_size,
        'sources_per_context':args.stage2_sources_per_context,
        'task_cost':float(output['task_cost'].mean().detach()),
        'raw_FSK':{key:float(output['components'][key].mean().detach())
                   for key in ('forbidden_region','stability','curvature')},
        'mgda':details,'finite_gradient_tensors':len(gradients),
        'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
        'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'optimizer_updates':0}
    (cli.output_dir/'preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('stage2_environment_split','safety_cost_config','privileged_cost_contract')},indent=2),flush=True)


if __name__=='__main__':
    main()
