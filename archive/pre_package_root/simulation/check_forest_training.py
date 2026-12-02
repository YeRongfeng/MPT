"""Real batch-8 GPU forward/backward preflight for the moved forest dataset."""
import json
from pathlib import Path
import pickle

import torch
from torch.utils.data import DataLoader

from dit.Models import PathMeanFlowTransformer
from map_config import SAFETY_COST_CONFIG
from posterior_pipeline import default_model_args, make_partial_dataset, prior_transport_loss


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/forest'
OUTPUT = ROOT/'simulation/diagnostics/forest_training_20261021'


def main():
    assert torch.cuda.is_available(), 'GPU training was requested; do not silently fall back to CPU'
    splits = {}
    sources = {}
    for split,paths_per_map in (('train',100),('val',10)):
        environments = sorted((DATA/split).glob('env*'))
        assert len(environments)==100
        site_ids,source_files = set(),set()
        for environment in environments:
            assert len(list(environment.glob('path_*.p')))==paths_per_map
            with (environment/'map.p').open('rb') as stream:
                map_data = pickle.load(stream)
            provenance = map_data['crop']['mother_map_sample']
            site_ids.add(provenance['site_id'])
            source_files.add(provenance['source_file'])
        assert site_ids=={'forest_'+split}
        splits[split] = {'environments':len(environments),'paths':len(environments)*paths_per_map,
                         'site_ids':sorted(site_ids),'source_files':sorted(source_files)}
        sources[split] = source_files
    assert sources['train'].isdisjoint(sources['val']), 'Raw source tiles overlap between train and val'
    print('forest dataset:',json.dumps(splits),flush=True)
    torch.manual_seed(20260821)
    dataset,_ = make_partial_dataset(str(DATA),'train',mask_seed=20260821,p_mask=.5,
        mask_source='uav',compute_stability_map=False,data_protocol='legacy')
    batch = next(iter(DataLoader(dataset,batch_size=8,num_workers=0)))
    model = PathMeanFlowTransformer(**default_model_args()).to('cuda')
    model.train()
    torch.cuda.reset_peak_memory_stats()
    loss,terms = prior_transport_loss(model,batch,'cuda',endpoint_curvature_weight=0.)
    assert bool(torch.isfinite(loss))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
    result = {'dataset_root':str(DATA),'splits':splits,
        'provided_splits_preserved':True,'source_tiles_disjoint':True,
        'physical_configuration':SAFETY_COST_CONFIG.to_dict(),
        'gpu':torch.cuda.get_device_name(0),'batch_size':8,'loss':float(loss.detach()),
        'used_examples':int(terms['used_examples']),
        'invalid_demo_curvature':int(terms['invalid_demo_curvature']),
        'skipped_demo_curvature':int(terms['skipped_demo_curvature']),
        'finite_gradient_tensors':len(gradients),
        'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
        'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,
        'optimizer_updates':0}
    (OUTPUT/'preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
