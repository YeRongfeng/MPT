"""Reproduce the joint development search; known48 are explicitly development."""
import json

import numpy as np

from geometry.scout import SCOUT_GEOMETRY
from simulation.search_hab_physical_axes_20261029 import RUN, OUT, queries, cyclic_sdf, confusion, write


def main():
    first=json.loads((RUN/'plane_trials.json').read_text())
    second=json.loads((RUN/'second_plane_validation/plane_trials.json').read_text())
    r1=[r for r in first['trials'] if r['stage']=='development']
    r2=[r for r in second['trials'] if r['stage']=='validation']
    rows=r1+r2
    observed=np.array([r['passed'] for r in rows])
    angles=sorted({r['angle_deg'] for r in rows});index={a:i for i,a in enumerate(angles)}
    q1=queries(r1,first['flat_references'],index)
    q2=queries(r2,second['flat_references'],index)
    ii,lo,w=[np.concatenate([q1[k],q2[k]],axis=0) for k in range(3)]
    alpha=np.radians(angles)[:,None]
    normals=np.stack([np.sin(alpha),np.zeros_like(alpha),np.cos(alpha)],-1)
    yaw=-np.pi+np.arange(36)*2*np.pi/36
    forward=np.stack(np.broadcast_arrays(np.cos(yaw),np.sin(yaw),-np.tan(alpha)*np.cos(yaw)),-1)
    forward/=np.linalg.norm(forward,axis=-1,keepdims=True)
    left=np.cross(normals,forward);g=SCOUT_GEOMETRY
    dx=np.abs(g.com_base_xyz_m[0]-g.com_height_flat_ground_m*forward[...,2]/normals[...,2])
    dy=np.abs(g.com_height_flat_ground_m*left[...,2]/normals[...,2])
    cache={};candidates=[]
    for a in np.r_[np.arange(.03,.249,.001),.249]:
        for b in np.r_[np.arange(.03,.29153,.001),.29153]:
            safe=(dx<a)&(dy<b);key=np.packbits(safe).tobytes()
            if key not in cache:
                sdf=cyclic_sdf(safe)
                accepted=((1-w)*sdf[ii,lo]+w*sdf[ii,(lo+1)%36]).min(axis=1)>=.15
                cache[key]=(confusion(accepted[:200],observed[:200]),confusion(accepted[200:],observed[200:]))
            m1,m2=cache[key]
            candidates.append(dict(a_m=float(a),b_m=float(b),domain200=m1,domain48=m2))

    def best(first_floor,second_floor):
        eligible=[r for r in candidates if all(r[k]['TP']>=floor[0] and r[k]['FP']<=floor[1]
                  for k,floor in [('domain200',first_floor),('domain48',second_floor)])]
        if not eligible:
            return dict(feasible_groups=0)
        winner=min(eligible,key=lambda r:(r['domain200']['FP']+r['domain48']['FP'],
                   -r['domain200']['TP']-r['domain48']['TP'],(r['a_m']-.249)**2+(r['b_m']-.29153)**2))
        return dict(feasible_groups=len(eligible),winner=winner)

    result=dict(evidence_label='all248_known_planes_promoted_to_development_no_independent_validation',
        group_count=len(candidates),unique_patterns=len(cache),
        dominates_original=best((61,31),(11,11)),
        dominates_previous_candidate=best((63,29),(13,7)),h_m=g.com_height_flat_ground_m)
    # Use a separate reproduction output; the candidate already frozen for
    # prospective validation is not overwritten or reselected.
    write(OUT/'joint_development_reproduced.json',result)
    previous=json.loads((OUT/'joint_development_result.json').read_text())
    assert result==previous, 'Development search failed to reproduce; do not interpret new validation as testing the same selection.'
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
