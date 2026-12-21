"""Persistent Blender triangle-crossing oracle, JSON lines over stdin/stdout."""
from pathlib import Path
import sys,json
import numpy as np
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
r=load_rig(ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz')
reg=np.load(ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz')
f=r.faces; groups=reg['coincident_groups'][f]; arms=[reg['near_faces'],reg['far_faces']];body=reg['body_faces'];dom=r.weights.argmax(1)
distal=[np.isin(dom[f[a]],bs).sum(1)>=2 for a,bs in zip(arms,[[14,15],[20,21]])]
coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None])
print('ORACLE_READY',flush=True)
for line in sys.stdin:
 try:
  req=json.loads(line)
  if req.get('quit'):break
  z=np.load(req['path']);rows=[]
  for t,(G,P) in enumerate(zip(z['R'],z['position'])):
   v=np.einsum('jab,njb->na',G,coeff)+r.weights@P;vv=v.tolist()
   bt=BVHTree.FromPolygons(vv,f[body].tolist(),all_triangles=True,epsilon=0.)
   sides=[]
   for s,a in enumerate(arms):
    at=BVHTree.FromPolygons(vv,f[a].tolist(),all_triangles=True,epsilon=0.)
    pp=[(i,j)for i,j in at.overlap(bt)if not np.intersect1d(groups[a[i]],groups[body[j]]).size]
    sides.append(dict(pairs=[[int(a[i]),int(body[j])]for i,j in pp],distal=sum(bool(distal[s][i])for i,j in pp)))
   rows.append(dict(frame=t,sides=sides))
  print('ORACLE_RESULT '+json.dumps(dict(rows=rows)),flush=True)
 except Exception as e:
  print('ORACLE_RESULT '+json.dumps(dict(error=repr(e))),flush=True)
