"""Blender triangle crossings at keys and subframes, frozen coverage both variants."""
from pathlib import Path
import sys,json
import numpy as np
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/salvage_arm_triangle_repair';r=load_rig(ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz');reg=np.load(ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz');z=np.load(OUT/'dense-motion.npz');f=r.faces;groups=reg['coincident_groups'][f];dom=r.weights.argmax(1);arms=[reg['near_faces'],reg['far_faces']];body=reg['body_faces'];distal=[np.isin(dom[f[a]],bs).sum(1)>=2 for a,bs in zip(arms,[[14,15],[20,21]])];coeff=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);out={}
for name in [key[:-2] for key in z.files if key.endswith('_R')]:
 rows=[]
 for t,(G,P) in enumerate(zip(z[name+'_R'],z[name+'_P'])):
  v=np.einsum('jab,njb->na',G,coeff)+r.weights@P;bodytree=BVHTree.FromPolygons(v.tolist(),f[body].tolist(),all_triangles=True,epsilon=0.);row=dict(time=float(z['times'][t]),sides=[])
  for side,a in enumerate(arms):
   atree=BVHTree.FromPolygons(v.tolist(),f[a].tolist(),all_triangles=True,epsilon=0.);pairs=[(i,j)for i,j in atree.overlap(bodytree)if not np.intersect1d(groups[a[i]],groups[body[j]]).size];dd=[(i,j)for i,j in pairs if distal[side][i]];row['sides'].append(dict(all=len(pairs),forearm_hand=len(dd),upperarm=len(pairs)-len(dd),distal_pairs=[[int(a[i]),int(body[j])]for i,j in dd]))
  rows.append(row)
 summary={}
 for side,label in enumerate(['near','far']):
  n=np.array([x['sides'][side]['forearm_hand']for x in rows]);u=np.array([x['sides'][side]['upperarm']for x in rows]);summary[label]=dict(distal_pair_samples=int(n.sum()),distal_samples_with_crossing=int((n>0).sum()),distal_max_pairs=int(n.max()),upperarm_pair_samples=int(u.sum()),upperarm_samples_with_crossing=int((u>0).sum()))
 out[name]=dict(summary=summary,frames=rows);print(name,summary,flush=True)
(OUT/'triangle-audit.json').write_text(json.dumps(out,indent=2)+'\n')
