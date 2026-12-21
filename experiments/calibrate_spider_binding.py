"""Suppress contralimb SkinTokens weights only in geodesically certain leg cores."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=R/'experiments/out/spider_walk';O=P/'skintokens';C=O/'calibrated';C.mkdir(exist_ok=False);r=load_rig(O/'rig_data.npz');feet=np.load(P/'foot-regions.npz');original=np.load(P/'original-mesh.npz');_,ix=cKDTree(original['vertices']).query(r.verts_world);masks=feet['masks'][:,ix]
# Every foot's dominant bone must have its own branch under one common trunk.
mean=masks.astype(float)@r.weights/masks.sum(1)[:,None];drivers=mean.argmax(1)
def ancestors(j):
 result=[]
 while j>=0:result.append(int(j));j=r.parents[j]
 return result
paths=[ancestors(j) for j in drivers];common=set(paths[0]).intersection(*map(set,paths[1:]));trunk=next(j for j in paths[0] if j in common);roots=[p[p.index(trunk)-1] for p in paths];assert len(set(roots))==8
labels=np.full(r.n_bones,-1,int)
for j in range(r.n_bones):
 for i,root in enumerate(roots):
  if root in ancestors(j):labels[j]=i
u,first,inv=np.unique(np.round(r.verts_world,6),axis=0,return_index=True,return_inverse=True);f=inv[r.faces];edges=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]];length=np.linalg.norm(u[edges[:,0]]-u[edges[:,1]],axis=1);g=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(u),len(u))).tocsr()
dist=np.array([dijkstra(g,directed=False,indices=np.unique(inv[m]),min_only=True) for m in masks]);owner=dist.argmin(0);ordered=np.sort(dist,axis=0);heads=r.arm_to_world(r.heads);hips=cKDTree(u).query(heads[roots])[1];reach=dist[np.arange(8),hips];assert np.isfinite(reach).all()
core=(ordered[0]<.85*reach[owner])&((ordered[1]-ordered[0])>.05)&(r.weights[:,labels>=0].sum(1)[first]>.8)
W=r.weights.copy();changed=[]
for i in range(8):
 take=core[inv]&(owner[inv]==i);own=r.weights[:,labels==i].sum(1);take &= own>.5
 wrong=(labels>=0)&(labels!=i);W[np.ix_(take,wrong)]=0;changed.append(int(take.sum()))
W/=W.sum(1)[:,None];assert np.isfinite(W).all() and np.allclose(W.sum(1),1) and ((W>0).sum(1)<=4).all()
z=dict(np.load(O/'rig_data.npz'));z['weights']=W.astype('float32');np.savez_compressed(C/'rig_data.npz',**z)
# Independent per-leg knee probes, not fitted to any recovered animation.
def skin_probe(weights,bone,angle):
 axis=np.array([0.,0.,1.]);cs,sn=np.cos(angle),np.sin(angle);Q=np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])
 desc=np.array([bone in ancestors(j) for j in range(r.n_bones)]);mass=weights[:,desc].sum(1);pivot=r.verts_arm*0+r.heads[bone];delta=(r.verts_arm-pivot)@Q.T+pivot-r.verts_arm;return r.verts_world+mass[:,None]*(delta@r.arm_world[:3,:3].T)
probes=[];records=[]
for i,root in enumerate(roots):
 chain=[j for j in range(r.n_bones) if r.parents[j]==root];assert len(chain)==1;knee=chain[0]
 for angle in [-.25,.25]:
  raw=skin_probe(r.weights,knee,angle);new=skin_probe(W,knee,angle);probes.append(new)
  displacement={}
  for label,points in [('raw',raw),('calibrated',new)]:
   shift=np.linalg.norm(points-r.verts_world,axis=1);displacement[label]=[float(shift[m].mean()) for m in masks]
  records.append(dict(leg=i,knee=r.bone_names[knee],angle=angle,foot_mean_displacement=displacement))
np.savez_compressed(C/'probes.npz',vertices=probes,faces=r.faces)
report=dict(policy='One deterministic contralimb-weight restriction in geodesically certain distal leg cores; no added influences, changed joints, pose fitting or model resampling.',parameters=dict(geodesic_reach_fraction=.85,runner_up_margin=.05,leg_mass_min=.8,own_leg_mass_min=.5),trunk=r.bone_names[trunk],leg_roots=[r.bone_names[j] for j in roots],vertices_changed=int(np.any(abs(W-r.weights)>1e-7,axis=1).sum()),selected_core_counts=changed,probes=records,raw_rig_sha256=hashlib.sha256((O/'rig_data.npz').read_bytes()).hexdigest(),limits='Small synthetic knee-rotation isolation probes only. Full recovered motion, proximal joint behavior and contacts remain untested.')
(C/'calibration.json').write_text(json.dumps(report,indent=2)+'\n');print('Changed weights on',report['vertices_changed'],'vertices; skeleton unchanged.')
for i in range(8):
 rows=[r for r in records if r['leg']==i];print(i,[(name,round(max(np.delete(row['foot_mean_displacement'][name],i).max() for row in rows),6)) for name in ['raw','calibrated']])
