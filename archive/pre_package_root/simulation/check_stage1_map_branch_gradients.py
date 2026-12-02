"""Check whether MF/endpoint gradients cancel specifically in the map route."""
import argparse
import json
from pathlib import Path

import torch

import posterior_pipeline as pipeline
from simulation.diagnose_stage1_loss_directions import alignment, bn_buffers, restore_bn
from simulation.run_forest_stage1_overfit import ROOT, load_fixed_batch


def group(name):
    if name.startswith('map_fe_block'):
        return 'map_encoder'
    if name.startswith('guidance_encoder'):
        return 'guidance'
    if name.startswith('dit_blocks') and '.regime_cross_attn.' in name:
        return 'path_cross_attention'
    return 'other'


def summarize(a, b, names):
    return {key: alignment([x for x, name in zip(a, names) if group(name)==key],
                           [x for x, name in zip(b, names) if group(name)==key])
            for key in ['map_encoder','guidance','path_cross_attention','other']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    batch, tasks = load_fixed_batch()
    results = {}
    for label, folder in [('previous','path_meanflow_forest_constrained_20261022'),
                          ('current','path_meanflow_forest_bn_fixed_20261026')]:
        saved = torch.load(ROOT/'data'/folder/'stage1_best.pth',map_location='cpu',weights_only=False)
        model = pipeline.PathMeanFlowTransformer(**saved['model_args']).to('cuda')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        del saved
        model.use_gradient_checkpoint=True
        parameters=list(model.parameters())
        names=[name for name,_ in model.named_parameters()]
        stats=bn_buffers(model)
        mean_mf=mean_endpoint=None
        records=[]
        for draw in range(args.draws):
            restore_bn(model,stats)
            model.train()
            torch.manual_seed(20261026+draw)
            captured=[]
            def capture(module,inputs,output):
                if module.training:captured.append(output)
            hook=model.register_forward_hook(capture)
            try:
                total,terms=pipeline.prior_transport_loss(model,batch,'cuda',
                    generator=torch.Generator(device='cuda').manual_seed(20261026+draw))
            finally:hook.remove()
            assert len(captured)==1
            endpoint=(captured.pop()-batch['path_coordinates']).square().mean()
            torch.testing.assert_close(endpoint.detach(),terms['endpoint'])
            total_grad=torch.autograd.grad(total,parameters,retain_graph=True,allow_unused=True)
            endpoint_grad=torch.autograd.grad(.25*endpoint,parameters,allow_unused=True)
            endpoint_cpu=[torch.zeros_like(parameter).flatten().cpu() if value is None else
                          value.detach().flatten().cpu()
                          for parameter,value in zip(parameters,endpoint_grad)]
            flow_cpu=[((torch.zeros_like(parameter) if full is None else full)-
                       (torch.zeros_like(parameter) if end is None else end)).detach().flatten().cpu()
                      for parameter,full,end in zip(parameters,total_grad,endpoint_grad)]
            if mean_mf is None:
                mean_mf=[v/args.draws for v in flow_cpu]
                mean_endpoint=[v/args.draws for v in endpoint_cpu]
            else:
                for dest,value in zip(mean_mf,flow_cpu):dest.add_(value,alpha=1./args.draws)
                for dest,value in zip(mean_endpoint,endpoint_cpu):dest.add_(value,alpha=1./args.draws)
            record=dict(draw=draw,flow=float(terms['flow']),endpoint=float(terms['endpoint']),
                        mf_vs_weighted_endpoint=summarize(flow_cpu,endpoint_cpu,names))
            records.append(record)
            print(label,draw,json.dumps(record['mf_vs_weighted_endpoint']),flush=True)
            del total_grad,endpoint_grad,total,endpoint,endpoint_cpu,flow_cpu
        restore_bn(model,stats)
        assert all(torch.equal(dict(model.named_buffers())[key],value) for key,value in stats.items())
        result=dict(records=records,mean_gradient_mf_vs_weighted_endpoint=
                    summarize(mean_mf,mean_endpoint,names))
        results[label]=result
        (args.output_dir/(label+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        del model,parameters,mean_mf,mean_endpoint,stats
        torch.cuda.empty_cache()
    (args.output_dir/'results.json').write_text(json.dumps(dict(
        evidence_label='train_only_zero_update_layerwise_branch_gradient_diagnostic',
        optimizer_updates=0,tasks=tasks,draws=args.draws,
        objective='unchanged MF + 0.25 endpoint MSE; both model states audited under current correct-buffer implementation',
        interpretation='Local gradient directions on fixed train tasks, not full-training causal attribution or AdamW step predictions',
        results=results),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
