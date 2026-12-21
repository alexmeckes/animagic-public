"""Blender ray test of fixed paw surface samples; truth stays local."""
from pathlib import Path
import json
import hashlib
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

P=Path(__file__).resolve().parent/'out/dog_camera_angle'
a=np.load(P/'truth.npz');rest=a['rest'];vertices=a['vertices'];faces=a['faces']
cameras=json.loads((P/'cameras.json').read_text())
height=float(np.ptp(rest[:,2]));tolerance=height*1e-4
regions={}
for side,sign in [('left',1),('right',-1)]:
    for limb,ysign in [('front',-1),('hind',1)]:
        mask=(rest[:,0]*sign>.025)&(rest[:,1]*ysign>.06)&(rest[:,2]<.035)
        ids=np.where(mask[faces].all(1))[0]
        assert len(ids)>=16
        ids=ids[np.linspace(0,len(ids)-1,min(64,len(ids)),dtype=int)]
        regions[limb+'_'+side]=ids
results={n:[] for n in cameras}
for i,v in enumerate(vertices):
    tree=BVHTree.FromPolygons(v.tolist(),faces.tolist(),all_triangles=True)
    for name,camera in cameras.items():
        direction=Vector(camera['direction']).normalized()
        row={'frame':i,'regions':{}}
        for region,ids in regions.items():
            points=v[faces[ids]].mean(1);visible=0
            for point in points:
                p=Vector(point.tolist());origin=p+direction*height*5
                hit,_,_,_=tree.ray_cast(origin,-direction,height*5+tolerance)
                visible+=int(hit is not None and (hit-p).length<=tolerance)
            row['regions'][region]=dict(visible_samples=visible,samples=len(ids),fraction=visible/len(ids))
        results[name].append(row)
summary={n:{r:float(np.mean([row['regions'][r]['fraction'] for row in rows])) for r in regions} for n,rows in results.items()}
out=dict(method='Orthographic visibility of up to64 fixed triangle-center samples in each low-paw patch; first hit must reach sample within1e-4opening height.',
    limits='Geometric surface-sample coverage, not visible image area, model attention, or anatomical certification. Some samples face away even without inter-limb occlusion. No inference consumes this truth.',
    truth_sha256=hashlib.sha256((P/'truth.npz').read_bytes()).hexdigest(),
    regions={k:v.tolist() for k,v in regions.items()},tolerance=tolerance,cases=results,summary=summary)
(P/'input-paw-visibility.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(summary,indent=2))
