"""Add outcome-blind, symmetric decision-boundary probes to the base40."""
import json
import shutil

import numpy as np
from scipy.ndimage import map_coordinates

from simulation.hab_operational_calibration_20261029 import ROOT,RUN,write


def main():
    val=RUN/'validation';assert not (val/'executions').exists()
    grid=np.load(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz')
    footprint=np.load(ROOT/'simulation/diagnostics/scout_parameters_20261016/map_my_scout_footprint.npz')
    fields={name:np.load(val/f'field_{name}.npz')['cost_map'] for name in ['original','candidate']}
    wrapped={name:np.concatenate([field[:,:,-1:],field,field[:,:,:1]],axis=-1) for name,field in fields.items()}
    free=footprint['free_yaw'].astype(bool);resolution=float(grid['x'][1]-grid['x'][0])
    rng=np.random.default_rng(20261031);selected={'original_only':[],'candidate_only':[]}
    proposals={}

    def evaluate(path):
        xy=path[:,:2];yaw=path[:,2]
        col=np.rint((xy[:,0]-grid['x'][0])/resolution).astype(int)
        row=np.rint((xy[:,1]-grid['y'][0])/resolution).astype(int)
        yf=((yaw+np.pi)%(2*np.pi))*36/(2*np.pi);lo=np.floor(yf).astype(int)%36;hi=(lo+1)%36
        if np.max(np.abs(xy))>19. or not np.all(free[row,col,lo]&free[row,col,hi]):return None
        coords=np.array([(xy[:,1]-grid['y'][0])/resolution,(xy[:,0]-grid['x'][0])/resolution,yf+1])
        return {name:float(map_coordinates(field,coords,order=1,mode='nearest').min()) for name,field in wrapped.items()}

    for direction in selected:
        accepted='original' if direction=='original_only' else 'candidate'
        rejected='candidate' if direction=='original_only' else 'original'
        seeds=np.argwhere((fields[accepted]>=.17)&(fields[rejected]<=.13)&free)
        rng.shuffle(seeds);proposals[direction]=len(seeds)
        for row,col,bin_index in seeds:
            x,y=float(grid['x'][col]),float(grid['y'][row]);theta=-np.pi+bin_index*2*np.pi/36
            # Different heading on the same terrain is a distinct operating
            # condition, but keep nearby parallel routes out of this probe set.
            if any(np.hypot(x-r['seed'][0],y-r['seed'][1])<1. and abs(np.arctan2(np.sin(theta-r['seed'][2]),np.cos(theta-r['seed'][2])))<np.pi/3 for r in selected[direction]):continue
            found=None
            for length in [2.,1.2]:
                for kappa in [0.,.5,-.5,1.,-1.]:
                    s=np.linspace(-length/2,length/2,201);yaw=theta+kappa*s
                    if kappa==0.:xy=np.c_[x+s*np.cos(theta),y+s*np.sin(theta)]
                    else:xy=np.c_[x+(np.sin(yaw)-np.sin(theta))/kappa,y-(np.cos(yaw)-np.cos(theta))/kappa]
                    yaw=(yaw+np.pi)%(2*np.pi)-np.pi;path=np.c_[xy,yaw]
                    margins=evaluate(path)
                    if margins is None or margins[accepted]<.17 or margins[rejected]>.13:continue
                    found=dict(seed=[x,y,float(theta)],path=path.tolist(),curvature=np.full(201,abs(kappa)).tolist(),
                        margins=margins,reference_curvature_m_inv=kappa,reference_length_m=length,
                        validation_stratum='boundary_'+direction)
                    break
                if found is not None:break
            if found is not None:selected[direction].append(found)
            if len(selected[direction])==10:break
    balanced=min(len(rows) for rows in selected.values())
    assert balanced>0,selected
    shutil.copy2(val/'manifest.json',val/'base40_manifest.json')
    shutil.copy2(val/'frozen_predictions.json',val/'base40_frozen_predictions.json')
    manifest=json.loads((val/'manifest.json').read_text())
    for task in manifest['tasks']:task['validation_stratum']='base40'
    for i in range(balanced):
        for direction in ['original_only','candidate_only']:
            proposal=selected[direction][i];path=np.array(proposal['path']);tid=len(manifest['tasks'])
            task={k:v for k,v in proposal.items() if k not in ['path','curvature','margins']}
            task.update(task_id=tid,start=path[0].tolist(),goal=path[-1].tolist())
            manifest['tasks'].append(task)
            write(val/'plans/calibration_reference'/f'task_{tid:03d}.json',dict(**task,
                method='calibration_reference',found=True,path=proposal['path'],curvature=proposal['curvature']))
    write(val/'manifest.json',manifest)
    original=json.loads((val/'base40_frozen_predictions.json').read_text())
    for label,prediction in original['predictions'].items():
        for task in manifest['tasks'][40:]:
            path=np.array(json.loads((val/'plans/calibration_reference'/f'task_{task["task_id"]:03d}.json').read_text())['path'])
            margin=evaluate(path)[label]
            prediction['rows'].append(dict(task_id=task['task_id'],minimum_legacy_esdf_m=margin,accepted=margin>=.15))
        prediction['accepted']=sum(row['accepted'] for row in prediction['rows'])
    write(val/'frozen_predictions.json',original)
    note=dict(amendment_before_any_validation_execution=True,candidate_unchanged=True,
        reason='Original40 have exactly identical screening predictions; cannot discriminate candidate from baseline.',
        base40_preserved=True,added_boundary_routes=2*balanced,total_routes=len(manifest['tasks']),
        symmetric_counts={direction:balanced for direction in selected},
        candidate_pool_counts=proposals,route_selection='full-bodyXY clearance, predicted margins>=0.17m versus<=0.13m; no observed outcomes used',
        diversity='nearby parallel routes excluded; opposite headings on same terrain can appear and are not independent terrain samples',
        interpretation='Base40 regular-route check plus deliberately enriched boundary diagnostic; not a natural-map success-rate estimate or final evidence')
    write(val/'BOUNDARY_ADDENDUM.json',note)
    print(json.dumps(note,indent=2))


if __name__=='__main__':main()
