"""FP-first development search around15:8:13.2; known data are not holdouts."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from simulation.hab_operational_calibration_20261029 import ROOT,RUN,write
from simulation.search_hab_physical_axes_20261029 import cyclic_sdf,confusion

OUT=ROOT/'simulation/diagnostics/hab_neighborhood_search_20261030'
PARENT=ROOT/'simulation/diagnostics/hab_theory_validation_20261030'


def main():
    OUT.mkdir(exist_ok=True)
    cohorts={}
    for name,path in [('load64',PARENT/'wrench_validation/trials.json'),
                      ('axis16',PARENT/'axis_cap_validation/trials.json'),
                      ('repeat8',PARENT/'wrench_validation/repeats36/trials.json')]:
        d=json.loads(path.read_text())
        cohorts[name]=[r for r in d['trials'] if r['stage']=='validation']
    rows=sum(cohorts.values(),[]);observed=np.array([r['passed'] for r in rows])
    angles=sorted({r['angle_deg'] for r in rows});lookup={a:i for i,a in enumerate(angles)}
    alpha=np.radians([r['angle_deg'] for r in rows]);heading=np.radians([r['heading_plane_deg'] for r in rows])
    yaw=np.arctan2(np.sin(heading),np.cos(alpha)*np.cos(heading))
    index=((yaw+np.pi)%(2*np.pi))*36/(2*np.pi);lo=np.floor(index).astype(int)%36;weight=index-np.floor(index)
    ii=np.array([lookup[r['angle_deg']] for r in rows])
    namespace=dict(torch=torch,np=np)
    exec((RUN/'frozen_legacy_predicate.py').read_text(),namespace)
    nx=torch.tensor(np.sin(np.radians(angles))[:,None],dtype=torch.float32)
    nz=torch.tensor(np.cos(np.radians(angles))[:,None],dtype=torch.float32)
    offsets={};start=0
    for name,subset in cohorts.items():offsets[name]=slice(start,start+len(subset));start+=len(subset)
    cache={}

    def evaluate(a,b):
        namespace['SAFETY_COST_CONFIG']=SimpleNamespace(stability_h_meters=15.,stability_a_meters=float(a),stability_b_meters=float(b))
        safe=namespace['compute_map_yaw_bins'](nx,torch.zeros_like(nx),nz,yaw_bins=36).numpy()[:,0]>.5
        key=np.packbits(safe).tobytes()
        if key not in cache:
            sdf=cyclic_sdf(safe)
            accepted=(1-weight)*sdf[ii,lo]+weight*sdf[ii,(lo+1)%36]>=.15
            cache[key]={name:confusion(accepted[sl],observed[sl]) for name,sl in offsets.items()}
        metrics=cache[key]
        return dict(a=float(a),b=float(b),FP=sum(m['FP'] for m in metrics.values()),
            TP=metrics['load64']['TP']+metrics['axis16']['TP'],metrics=metrics)

    theory=json.loads((PARENT/'axis_cap_validation/frozen_candidate.json').read_text())
    bcap=theory['max_edge_h15_exact']
    bb=np.r_[np.round(np.arange(10.,13.201,.05),4),bcap]
    aa=np.round(np.arange(6.,11.001,.05),4)
    candidates=[evaluate(a,b) for a in aa for b in bb if a<=b]
    current=evaluate(8.,13.2)
    # Repeats constrain FP, but do not get extra weight in the TP objective.
    eligible=[r for r in candidates if r['FP']<=current['FP'] and r['TP']>=current['TP']]
    best_key=min((r['FP'],-r['TP']) for r in eligible)
    ties=[r for r in eligible if (r['FP'],-r['TP'])==best_key]
    fixed=[r for r in ties if r['b']==13.2]
    result=dict(evidence_label='all_known_load80_and_repeat8_development_search_not_independent_validation',
        priority='minimize FP over all known load outcomes/repeats, then maximize TP over main80; no weighting of repeated TP',
        fixed_h=15.,physics_long_edge_cap=bcap,grid_groups=len(candidates),unique_label_patterns=len(cache),
        current=current,best_objective=list(best_key),tied_groups=len(ties),
        tied_a_range=[min(r['a'] for r in ties),max(r['a'] for r in ties)],
        tied_b_range=[min(r['b'] for r in ties),max(r['b'] for r in ties)],
        fixed_b13p2_a_range=[min(r['a'] for r in fixed),max(r['a'] for r in fixed)] if fixed else None,
        fixed_b13p2_ties=fixed,no_new_simulation=True,no_production_change=True,
        all_previous_load_validation_explicitly_promoted_to_development=True)
    write(OUT/'grid.json',candidates);write(OUT/'result.json',result)
    brief={k:v for k,v in result.items() if k!='fixed_b13p2_ties'}
    print(json.dumps(brief,indent=2))


if __name__=='__main__':
    main()
