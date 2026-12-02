"""Real constrained-target batch-8 GPU backward check; no optimizer update."""
import json
from pathlib import Path
import sys
import time

ROOT=Path('/home/sdu/MPT')
sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import default_collate
from geometry.constrained_training import RejectedTarget
from map_config import SAFETY_COST_CONFIG,STABILITY_MAP_FILENAME
from dataLoader_dit import STABILITY_MAP_SEMANTIC_VERSION
from posterior_pipeline import make_partial_dataset,default_model_args,prior_transport_loss
from dit.Models import PathMeanFlowTransformer

DATA=ROOT/'data/forest_hab_15_9_9p1_yaw_v5_20261104'
OUTPUT=ROOT/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105'

def main():
    assert torch.cuda.is_available(),'Stage1 GPU requested; no CPU fallback'
    torch.manual_seed(20260821)
    cache_report=json.loads((ROOT/'simulation/diagnostics/forest_yaw_v5_cache_20261105/verification.json').read_text())
    assert cache_report['status']=='passed'
    assert cache_report['train_verified']==cache_report['val_verified']==100
    assert cache_report['semantic_version']==STABILITY_MAP_SEMANTIC_VERSION
    dataset,environments=make_partial_dataset(str(DATA),'train',mask_seed=20260821,p_mask=.5,
        mask_source='uav',dynamic_mask_noise=False,data_protocol='legacy',
        constrained_target_cache=OUTPUT/'target_cache_yaw_v5/train')
    assert len(environments)==100 and len(dataset)==10000
    items=[];selected=[];rejected=[];began=time.monotonic()
    for base in [0,100,1000,2500,5000,7500,9000,9900]:
        for index in range(base,base+10):
            print(json.dumps(dict(phase='fitting_preflight_target',index=index,accepted=len(items),seconds=round(time.monotonic()-began,1))),flush=True)
            item=dataset.get_item(index,mask_variant=0,noise_seed=20260821+index)
            if isinstance(item,RejectedTarget):
                rejected.append(dict(index=index,reasons=list(item.reasons)));continue
            items.append(item);selected.append(index);break
    assert len(items)==8,dict(selected=selected,rejected=rejected)
    batch=default_collate(items)
    torch.manual_seed(20260821)
    model=PathMeanFlowTransformer(**default_model_args()).to('cuda')
    model.train();torch.cuda.reset_peak_memory_stats()
    print('Running real batch-8 Stage1 GPU forward/backward',flush=True)
    loss,terms=prior_transport_loss(model,batch,'cuda',endpoint_curvature_weight=0.)
    assert bool(torch.isfinite(loss)),loss
    loss.backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
    result=dict(passed=True,dataset_root=str(DATA),selected_indices=selected,rejected_targets=rejected,
      target_cache=str(OUTPUT/'target_cache_yaw_v5/train'),stability_cache=STABILITY_MAP_FILENAME,
      stability_semantics=STABILITY_MAP_SEMANTIC_VERSION,safety_cost_config=SAFETY_COST_CONFIG.to_dict(),
      gpu=torch.cuda.get_device_name(0),batch_size=8,loss=float(loss.detach()),
      used_examples=int(terms['used_examples']),finite_gradient_tensors=len(gradients),
      peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
      peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
      optimizer_updates=0,seconds=time.monotonic()-began)
    (OUTPUT/'GPU_PREFLIGHT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
