"""Train-only weight interventions; no training or deployment of mixed weights."""
import argparse
import json
from pathlib import Path

import torch
from torch.func import functional_call

import posterior_pipeline as pipeline
from simulation.run_forest_stage1_overfit import ROOT, EVAL_SEED, load_fixed_batch
from simulation.diagnose_stage1_map_dependency import path_difference


def component(name):
    if name.startswith('map_fe_block'):
        return 'map_encoder'
    if name.startswith('guidance_encoder.'):
        return 'guidance'
    if name.startswith('dit_blocks.') and '.regime_cross_attn.' in name:
        return 'path_cross_attention'
    return 'other'


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    new = torch.load(ROOT/'data/path_meanflow_forest_bn_fixed_20261026/stage1_best.pth',
                     map_location='cpu', weights_only=False)
    model = pipeline.PathMeanFlowTransformer(**new['model_args']).to('cuda')
    model.load_state_dict(new['model_state_dict'], strict=True)
    del new
    model.eval()
    model.use_gradient_checkpoint = False
    old = torch.load(ROOT/'data/path_meanflow_forest_constrained_20261022/stage1_best.pth',
                     map_location='cpu', weights_only=False)['model_state_dict']
    current = dict(model.named_parameters()) | dict(model.named_buffers())
    old = {name: value.to('cuda') for name, value in old.items()
           if component(name) != 'other'}
    versions = {name: value._version for name, value in model.named_parameters()}
    start, goal = pipeline.normalize_poses(batch['start_pose'], batch['goal_pose'],12.,'cuda')
    source = torch.randn(8,8,22,2,device='cuda',
        generator=torch.Generator(device='cuda').manual_seed(EVAL_SEED))
    one, zero = torch.ones(8,device='cuda'), torch.zeros(8,device='cuda')
    variants = dict(original=set(), old_cnn={'map_encoder'},
        old_guidance={'guidance'}, old_path_cross_attention={'path_cross_attention'},
        old_guidance_and_path_cross_attention={'guidance','path_cross_attention'},
        old_entire_map_route={'map_encoder','guidance','path_cross_attention'})
    results = {}
    for name, replaced in variants.items():
        state = {key: old[key] if component(key) in replaced else value
                 for key, value in current.items()}
        rows = []
        for draw in range(8):
            inputs = (source[:,draw],one,zero,start,goal)
            original = functional_call(model,state,(batch['map'],*inputs),strict=True)
            swapped = functional_call(model,state,(batch['map'].roll(1,0),*inputs),strict=True)
            rows.append(dict(source_index=draw,
                map_swap_change_m=path_difference(model,swapped,original,start,goal),
                original_expert_rmse_m=path_difference(model,original,batch['path_coordinates'],start,goal)))
        results[name] = dict(replaced_components=sorted(replaced),
            replaced_tensors=sum(component(key) in replaced for key in current),
            records=rows, mean={key:sum(row[key] for row in rows)/8
                for key in ['map_swap_change_m','original_expert_rmse_m']})
        print(name,json.dumps(results[name]['mean']),flush=True)
    assert all(value._version==versions[name] for name,value in model.named_parameters())
    actual = model(batch['map'], source[:,0],one,zero,start,goal)
    functional = functional_call(model,current,(batch['map'],source[:,0],one,zero,start,goal),strict=True)
    torch.testing.assert_close(actual,functional,rtol=0,atol=0)
    payload = dict(evidence_label='train_only_readonly_module_weight_intervention_not_a_fix',
        optimizer_updates=0, original_weights_updated=False, mixed_checkpoint_saved=False,
        tasks=tasks, sources_per_task=8, source_seed=EVAL_SEED,
        limitation='Locates effects of trained components; not causal attribution to a training hyperparameter. Mixed feature spaces may be incompatible.',
        results=results)
    (args.output_dir/'results.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
