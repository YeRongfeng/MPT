"""Independent one-step cross-batch diagnostic, without checkpoint updates."""
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

import posterior_pipeline as pp

ROOT = Path('/home/sdu/MPT')
OUT = ROOT/'simulation/diagnostics/mgda_cross_batch_20261107'
COMPONENTS = ('forbidden_region', 'stability', 'curvature')


def run_model(name, path, dataset, tasks, mask_variant):
    model, _, checkpoint = pp.load_model(path, 'cuda')
    original = {k: v.detach().cpu().clone() for k,v in checkpoint['model_state_dict'].items()}
    del checkpoint
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()
    model.use_gradient_checkpoint = False
    batches = []
    sources = []
    for b in range(8):
        batches.append(default_collate([dataset.get_item(t['index'], mask_variant=mask_variant)
                                       for t in tasks[b*4:b*4+4]]))
        sources.append(torch.randn(16, model.num_edges, 2, device='cuda',
            generator=torch.Generator(device='cuda').manual_seed(20410000+b)))

    def forward(b):
        return pp._direct_cost_forward(model, batches[b], 'cuda', sources_per_context=4, source=sources[b])

    with torch.no_grad():
        baseline = []
        for b in range(8):
            output = forward(b)
            baseline.append([float(output['components'][k].mean()) for k in COMPONENTS])
        del output
    deltas = np.zeros((8,8,3))
    steps = []
    for b in range(8):
        model.load_state_dict(original)
        model.zero_grad(set_to_none=True)
        output = forward(b)
        details = pp._direct_cost_mgda_update(model, output, 'cuda')
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        scale = min(1., 1./max(norm,1e-12))
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-1e-5)
            for j in range(8):
                after = forward(j)
                deltas[b,j] = [float(after['components'][k].mean())-baseline[j][i]
                               for i,k in enumerate(COMPONENTS)]
        steps.append(dict(batch=b, mgda=details, clip_scale=scale,
                          predicted_own_stability_delta=-1e-5*scale*details['mgda_dot_S']))
        print(name, 'step', b, 'own_S_delta',deltas[b,b,1],
              'fixed_pool_S_delta',deltas[b,:,1].mean(),flush=True)
        del output, after
    model.load_state_dict(original)
    stability = deltas[:,:,1]
    off_diagonal = stability[~np.eye(8,dtype=bool)]
    summary = dict(own_stability_improved_steps=int((np.diag(stability)<0).sum()),
        off_batch_stability_worse_pairs=int((off_diagonal>1e-6).sum()),
        off_batch_pairs=56, fixed_pool_stability_worse_steps=int((stability.mean(1)>1e-6).sum()),
        mean_own_stability_delta=float(np.diag(stability).mean()),
        mean_off_batch_stability_delta=float(off_diagonal.mean()),
        mean_fixed_pool_stability_delta=float(stability.mean()))
    result = dict(summary=summary, tasks=tasks, mask_variant=mask_variant,
        components=COMPONENTS, baseline_components=baseline, steps=steps,
        cross_batch_component_deltas=deltas.tolist(), checkpoints_modified=False,
        model_restored_between_steps=True, independent_steps_not_training=True)
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(name,'SUMMARY',summary,flush=True)
    del model, original, sources
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main():
    OUT.mkdir(exist_ok=False)
    diagnostic=json.loads((ROOT/'simulation/diagnostics/stage2_yaw_stability_20261107/fixed_train_comparison.json').read_text())
    tasks = [diagnostic['tasks'][i] for i in np.linspace(0,99,32,dtype=int)]
    dataset,_=pp.make_partial_dataset(ROOT/'data/forest_hab_15_9_9p1_yaw_v5_20261104','train',
        compute_stability_map=True,mask_seed=20260821,p_mask=1.,mask_mode='stage2_independent',
        mask_source='uav',dynamic_mask_noise=False)
    summaries = {}
    for name, path, variant in [
        ('stage1_initial',ROOT/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_20261105/stage1_best.pth',1),
        ('stage2_final',ROOT/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106/stage2_best.pth',20)]:
        summaries[name]=run_model(name,path,dataset,tasks,variant)
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__=='__main__':
    main()
