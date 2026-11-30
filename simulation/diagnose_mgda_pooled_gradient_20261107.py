"""Test accumulating each objective BEFORE MGDA; independent temporary steps."""
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

import posterior_pipeline as pp

ROOT=Path('/home/sdu/MPT')
OUT=ROOT/'simulation/diagnostics/mgda_cross_batch_20261107'
COMPONENTS=('forbidden_region','stability','curvature')


def test(name,path,variant,ds,tasks):
    model,_,checkpoint=pp.load_model(path,'cuda')
    original={k:v.detach().cpu().clone() for k,v in checkpoint['model_state_dict'].items()}
    del checkpoint
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()
    model.use_gradient_checkpoint=False
    parameters=list(model.parameters())
    accum=[[torch.zeros_like(p,device='cpu') for p in parameters] for _ in range(3)]
    batches=[default_collate([ds.get_item(t['index'],mask_variant=variant) for t in tasks[b*4:b*4+4]]) for b in range(8)]
    sources=[torch.randn(16,model.num_edges,2,device='cuda',generator=torch.Generator(device='cuda').manual_seed(20410000+b)) for b in range(8)]
    before=[]
    with torch.no_grad():
        for b in range(8):
            result=pp._direct_cost_forward(model,batches[b],'cuda',sources_per_context=4,source=sources[b])
            before.append([float(result['components'][k].mean()) for k in COMPONENTS])
        del result
    for b in range(8):
        result=pp._direct_cost_forward(model,batches[b],'cuda',sources_per_context=4,source=sources[b])
        for i,k in enumerate(COMPONENTS):
            grads=torch.autograd.grad(result['components'][k].mean(),parameters,retain_graph=i<2,allow_unused=True)
            for dst,g in zip(accum[i],grads):
                if g is not None:dst.add_(g.detach().cpu(),alpha=1/8)
            del grads
        del result
        print(name,'accumulated',b+1,'/8',flush=True)
    gram=torch.zeros(3,3,dtype=torch.float64)
    for i in range(3):
        for j in range(i,3):
            value=sum(float((a*b).sum()) for a,b in zip(accum[i],accum[j]))
            gram[i,j]=gram[j,i]=value
    solution=pp.solve_mgda_active_set(gram)
    for index,p in enumerate(parameters):
        combined=sum(float(solution['alpha'][i])*accum[i][index] for i in range(3))
        p.grad=combined.to(p.device)
    norm=float(torch.nn.utils.clip_grad_norm_(parameters,1.))
    scale=min(1.,1/max(norm,1e-12))
    after=[]
    with torch.no_grad():
        for p in parameters:
            if p.grad is not None:p.add_(p.grad,alpha=-1e-5)
        for b in range(8):
            result=pp._direct_cost_forward(model,batches[b],'cuda',sources_per_context=4,source=sources[b])
            after.append([float(result['components'][k].mean()) for k in COMPONENTS])
        model.load_state_dict(original)
    mean_before=np.mean(before,axis=0)
    mean_after=np.mean(after,axis=0)
    record=dict(components=COMPONENTS,pool_contexts=32,pool_candidates=128,
        alpha=solution['alpha'].tolist(),mean_before=mean_before.tolist(),mean_after=mean_after.tolist(),
        mean_deltas=(mean_after-mean_before).tolist(),
        predicted_deltas=(-1e-5*scale*(gram@solution['alpha'])).tolist(),
        per_batch_before=before,per_batch_after=after,
        weights_restored=True,checkpoint_written=False,independent_temporary_step=True)
    (OUT/(name+'_pooled_step.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(name,'POOLED',record,flush=True)
    del model,original,parameters,accum,result,batches,sources
    gc.collect()
    torch.cuda.empty_cache()


def main():
    tasks=json.loads((OUT/'stage1_initial.json').read_text())['tasks']
    ds,_=pp.make_partial_dataset(ROOT/'data/forest_hab_15_9_9p1_yaw_v5_20261104','train',
        compute_stability_map=True,mask_seed=20260821,p_mask=1.,mask_mode='stage2_independent',
        mask_source='uav',dynamic_mask_noise=False)
    test('stage1_initial',ROOT/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/stage1_best.pth',1,ds,tasks)
    test('stage2_final',ROOT/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/stage2_best.pth',20,ds,tasks)


if __name__=='__main__':
    main()
