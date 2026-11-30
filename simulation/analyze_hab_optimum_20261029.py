"""Audit empirical optimality using development data only; do not reselect on validation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from simulation.hab_operational_calibration_20261029 import RUN,write

OUT=RUN/'optimality_audit'


def main():
    OUT.mkdir(exist_ok=True)
    payload=json.loads((RUN/'plane_trials.json').read_text())
    rows=[r for r in payload['trials'] if r['stage']=='development']
    observed=np.array([r['passed'] for r in rows])
    angles=sorted({r['angle_deg'] for r in rows});angle_index={a:i for i,a in enumerate(angles)}
    slope=torch.tensor(np.radians(angles),dtype=torch.float32)
    nx,nz=torch.sin(slope),torch.cos(slope)
    bins=torch.linspace(-torch.pi,torch.pi,37)[:-1]
    local=torch.atan2(torch.sin(bins)[None,:]/nz[:,None],torch.cos(bins)[None,:])
    radius=15*torch.tan(torch.atan2(nx.abs(),nz.abs()))
    short=(radius[:,None]*torch.sin(local).abs()).numpy()
    long=(radius[:,None]*torch.cos(local).abs()).numpy()
    cyclic=np.abs(np.arange(36)[:,None]-np.arange(36)[None,:]);distance=np.minimum(cyclic,36-cyclic)*(2*np.pi/36)*1.4
    queries=[]
    for row in rows:
        alpha=np.radians(row['angle_deg']);phi=np.radians(row['heading_plane_deg'])+np.array(payload['flat_references'][row['mode']]['yaw'])
        yaw=np.arctan2(np.sin(phi),np.cos(alpha)*np.cos(phi));index=((yaw+np.pi)%(2*np.pi))*36/(2*np.pi)
        queries.append((angle_index[row['angle_deg']],np.floor(index).astype(int)%36,index-np.floor(index)))

    namespace=dict(torch=torch,np=np)
    exec((RUN/'frozen_legacy_predicate.py').read_text(),namespace)
    state_cache={};checked=0

    def evaluate(a,b,verify=False):
        nonlocal checked
        # Direct original implementation determines the states. The analytic
        # breakpoints below only propose intervals; they do not replace it.
        namespace['SAFETY_COST_CONFIG']=SimpleNamespace(stability_h_meters=15.,stability_a_meters=float(a),stability_b_meters=float(b))
        # Use exactly the inputs used by the original fitting function.
        true_nx=torch.tensor(np.sin(np.radians(angles))[:,None],dtype=torch.float32)
        true_nz=torch.tensor(np.cos(np.radians(angles))[:,None],dtype=torch.float32)
        safe=(namespace['compute_map_yaw_bins'](true_nx,torch.zeros_like(true_nx),true_nz,yaw_bins=36)[:,0].numpy()>.5)
        checked+=1
        key=np.packbits(safe).tobytes()
        if key not in state_cache:
            sdf=[]
            for flags in safe:
                if flags.all():sdf.append(np.full(36,50.))
                elif not flags.any():sdf.append(np.full(36,-50.))
                else:sdf.append(np.min(np.where(~flags[None,:],distance,np.inf),axis=1)-np.min(np.where(flags[None,:],distance,np.inf),axis=1))
            sdf=np.array(sdf)
            accepted=np.array([np.min((1-w)*sdf[i,lo]+w*sdf[i,(lo+1)%36])>=.15 for i,lo,w in queries])
            state_cache[key]=(int((accepted&observed).sum()),int((accepted&~observed).sum()))
        tp,fp=state_cache[key]
        return dict(a=float(a),b=float(b),retained_pass=tp,accepted_fail=fp)

    scope=payload['scope'];coarse=[]
    for a in scope['candidate_min_edges']:
        for b in scope['candidate_max_edges']:
            if a<=b:coarse.append(evaluate(a,b))
    chosen=next(r for r in coarse if r['a']==8.5 and r['b']==10.)
    assert (chosen['retained_pass'],chosen['accepted_fail'])==(63,29)
    old=next(r for r in coarse if r['a']==8. and r['b']==15.)
    eligible=[r for r in coarse if r['retained_pass']>=old['retained_pass']]
    objective=min((r['accepted_fail'],-r['retained_pass']) for r in eligible)
    ties=[r for r in eligible if (r['accepted_fail'],-r['retained_pass'])==objective]
    # The finite bin labels change only at component-demand thresholds. Merge
    # sub-1e-5 parameter slivers, below float/input-model resolution; evaluate
    # interiors of all resulting positive ordered parameter intervals.
    def events(values):
        values=np.sort(np.r_[0.,np.asarray(values).ravel(),15.1])
        merged=[0.]
        for v in values:
            if v-merged[-1]>1e-5:merged.append(float(v))
        if merged[-1]<15.1:merged.append(15.1)
        return np.array(merged)
    aa,bb=events(short),events(long);interval_rows=[]
    for a0,a1 in zip(aa[:-1],aa[1:]):
        for b0,b1 in zip(bb[:-1],bb[1:]):
            if a0>=b1:continue
            a=(a0+a1)/2;b=(b0+b1)/2
            if a>b:
                a=a0+(min(a1,b1)-a0)/3
                b=max(b0,a)+(b1-max(b0,a))*2/3
            if not (a0<a<a1 and b0<b<b1 and a<=b):continue
            row=evaluate(a,b);row.update(a_interval=[float(a0),float(a1)],b_interval=[float(b0),float(b1)])
            interval_rows.append(row)
    feasible=[r for r in interval_rows if r['retained_pass']>=old['retained_pass']]
    fine_objective=min((r['accepted_fail'],-r['retained_pass']) for r in feasible)
    best_intervals=[r for r in feasible if (r['accepted_fail'],-r['retained_pass'])==fine_objective]
    # A frontier shows the tradeoff, rather than concealing it behind weights.
    frontier=[]
    for fp in sorted({r['accepted_fail'] for r in interval_rows}):
        subset=[r for r in interval_rows if r['accepted_fail']<=fp]
        tp=max(r['retained_pass'] for r in subset)
        if not frontier or tp>frontier[-1]['retained_pass']:
            actual=min(r['accepted_fail'] for r in subset if r['retained_pass']==tp)
            frontier.append(dict(accepted_fail=actual,retained_pass=tp))
    result=dict(evidence_label='development_only_empirical_optimality_audit_not_new_validation',
        h_fixed=15.,development_cases=200,operational_pass_cases=int(observed.sum()),
        original=old,reported_candidate=chosen,coarse_groups=len(coarse),
        coarse_optimal_objective=list(objective),coarse_tied_groups=len(ties),coarse_ties=ties,
        interval_cells_checked=len(interval_rows),unique_label_patterns=len(state_cache),
        interval_best_objective=list(fine_objective),interval_best_cells=len(best_intervals),best_intervals=best_intervals,
        reported_candidate_matches_interval_best=(chosen['accepted_fail'],-chosen['retained_pass'])==fine_objective,
        pass_floor=old['retained_pass'],pareto_front=frontier,
        original_implementation_evaluations=checked,
        caveats=['Only the fixed200 development conditions and the old predicate family are optimized.',
            'Breakpoint interiors audited to1e-5 parameter resolution; no formal continuous proof at float boundary lines.',
            'Heldout results were not read for search or reselection; previously validated candidate remains unchanged.',
            'Known vehicle geometry does not identify a task-independent optimum for surrogate operating margins.'])
    write(OUT/'results.json',result)
    (OUT/'coarse_grid.csv').write_text('a,b,retained_pass,accepted_fail\n'+'\n'.join(f'{r["a"]},{r["b"]},{r["retained_pass"]},{r["accepted_fail"]}' for r in coarse)+'\n')
    write(OUT/'interval_cells.json',interval_rows)
    brief={k:result[k] for k in ['coarse_groups','coarse_tied_groups','interval_cells_checked','unique_label_patterns','coarse_optimal_objective','interval_best_objective','reported_candidate_matches_interval_best']}
    brief['coarse_ties']=ties
    brief['best_interval_examples']=best_intervals[:6]
    print(json.dumps(brief,indent=2))


if __name__=='__main__':main()
