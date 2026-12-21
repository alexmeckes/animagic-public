"""Read-only localization of crossings missed by the fitted point surrogate."""
import json
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from experiments.salvage_arm_contact_control import Control,OUT,REGIONS
from experiments.salvage_walk_posture_fit import vertices
from experiments.salvage_goofy_fall import dump

c=Control(); reg=np.load(REGIONS); bodyfaces=c.r.faces[reg['body_faces']]
audit=json.loads((OUT/'triangle-audit.json').read_text()); result={}
for name,seed in [('truth_start_full','truth'),('perturbed_full','initial')]:
    rows=audit[name]['frames']; key=max(range(64),key=lambda t:rows[4*t]['sides'][0]['forearm_hand'])
    pairs=rows[4*key]['sides'][0]['distal_pairs']; ids=np.unique(c.r.faces[[a for a,b in pairs]])
    V=vertices(c.r,dict(np.load(OUT/(name+'.npz'))))[key]
    seedV=vertices(c.r,dict(np.load(OUT/(seed+'.npz'))))[key]
    values={}
    for label,v in [('frozen_initializer_body',seedV),('actual_posed_body',V)]:
        tri=v[bodyfaces]; n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-12)
        _,ix=cKDTree(tri.mean(1)).query(V[ids],k=32)
        cp=trimesh.triangles.closest_point(tri[ix.reshape(-1)],np.repeat(V[ids],32,axis=0)).reshape(len(ids),32,3)
        best=np.linalg.norm(cp-V[ids,None],axis=-1).argmin(1)
        signed=np.sum((V[ids]-cp[np.arange(len(ids)),best])*n[ix[np.arange(len(ids)),best]],axis=-1)
        values[label]=[dict(vertex=int(i),bone=c.r.bone_names[c.dom[i]],sampled_in_loss=bool(i in c.ids),signed_distance=float(d))for i,d in zip(ids,signed)]
    result[name]=dict(key_frame=key,distal_crossing_pairs=len(pairs),arm_vertices=len(ids),
                      sampled_arm_vertices=int(np.isin(ids,c.ids).sum()),
                      crossing_body_dominant_bones=sorted(set(c.r.bone_names[c.dom[i]] for a,b in pairs for i in c.r.faces[b])),
                      distances=values)
dump(OUT/'missed-contact-diagnosis.json',result)
print(json.dumps(result,indent=2))
