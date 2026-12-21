"""Actual triangle intersections on posed skin; no convex-envelope proxy."""
from pathlib import Path
import sys,json
import numpy as np
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/salvage_walk_arm_intersection';OUT.mkdir(parents=True,exist_ok=True)
r=load_rig(ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz');z=np.load(ROOT/'experiments/out/salvage_walk_reattach_arms/candidate.npz');V=np.einsum('tjab,njb->tna',z['R'],r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]))+np.einsum('nj,tja->tna',r.weights,z['position']);faces=r.faces;dom=r.weights.argmax(1)
_,group=np.unique(np.round(r.verts_arm,6),axis=0,return_inverse=True);gf=group[faces];arm=[np.isin(dom,[13,14,15]),np.isin(dom,[19,20,21])];af=[a[faces].sum(1)>=2 for a in arm];body=~(af[0]|af[1]);body &= (r.verts_arm[faces].mean(1)[:,2]>.18)&(r.verts_arm[faces].mean(1)[:,2]<.65)
results=[]
for t,v in enumerate(V):
 tree=BVHTree.FromPolygons(v.tolist(),faces.tolist(),all_triangles=True,epsilon=0.);pairs=[]
 for a,b in tree.overlap(tree):
  if a>=b or np.intersect1d(gf[a],gf[b]).size:continue
  for s in [0,1]:
   if af[s][a] and body[b]:pairs.append([s,a,b])
   elif af[s][b] and body[a]:pairs.append([s,b,a])
 results.append(dict(frame=t,count=len(pairs),pairs=pairs))
print(json.dumps([dict(frame=x['frame'],count=x['count'])for x in results]),flush=True)
np.savez_compressed(OUT/'regions.npz',near_faces=np.flatnonzero(af[0]),far_faces=np.flatnonzero(af[1]),body_faces=np.flatnonzero(body),coincident_groups=group)
(OUT/'baseline-triangle-intersections.json').write_text(json.dumps(results,indent=2)+'\n')
