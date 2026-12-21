"""Bounded minimum-abduction search using actual nonlocal triangle crossings."""
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/salvage_walk_distal_clearance';BASE=ROOT/'experiments/out/salvage_walk_reattach_arms';DIAG=ROOT/'experiments/out/salvage_walk_arm_intersection';OUT.mkdir(parents=True,exist_ok=True);assert not(OUT/'candidate.npz').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,z):p.write_text(json.dumps(z,indent=2)+'\n')
r=load_rig(ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz');base=dict(np.load(BASE/'candidate.npz'));param=np.radians(json.loads((BASE/'fit.json').read_text())['parameters_deg']);reg=np.load(DIAG/'regions.npz');faces=r.faces;restcent=r.verts_arm[faces].mean(1);dom=r.weights.argmax(1);armfaces=[ids[np.isin(dom[faces[ids]],bs).sum(1)>=2]for ids,bs in zip([reg['near_faces'],reg['far_faces']],[[14,15],[20,21]])];bodyfaces=reg['body_faces'];cf=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]);coincident=reg['coincident_groups'];groups=coincident[faces];T=len(base['R'])
paths=[Path(__file__),BASE/'candidate.npz',BASE/'fit.json',DIAG/'regions.npz',DIAG/'baseline-triangle-intersections.json',DIAG/'fit.json',ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz']
save(OUT/'protocol.json',dict(hypothesis='Expanded body hull and full-arm feasibility overconstrain local upperarm skin folds. Isolate forearm/hand versus body triangle crossings, finding minimal outward corrections with existing swing and elbow bend fixed.',budget='One bounded geometric search per side/frame:0..24deg in2deg brackets then3bisections; add1deg margin, three conservative smoothing passes. This is feasibility search, no source-score sweep.',fixed='Existing skin and all nonarm transforms; arm swing/elbow flex; only outward abduction and downstream arm FK change.',collision='Frozen body region from diagnosis; arm faces must have at least2vertices dominated by forearm/hand. Exclude shared/coincident vertices only, no rest-distance filter. Upperarm/shoulder intersections excluded from optimization but reported separately by whole-arm audit. No global collision-free claim.',unknown='Forearm/hand region inferred from binding; actual triangles tested. Upperarm/shoulder folds and unresolved skin defects remain separately measured.',evaluation='Same frozen triangle regions and partition before/after, at64keys and253SLERP/FKsamples, original source hand errors, deformation and both-view review.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
nonlocal_pair=[]
for ids in armfaces:
 nonlocal_pair.append(np.ones((len(ids),len(bodyfaces)),dtype=bool))
def Rx(x):c,s=np.cos(x),np.sin(x);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(x):c,s=np.cos(x),np.sin(x);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def pose(t,deltas):
 G=base['R'][t].copy();P=base['position'][t].copy()
 for side,(u,e,h)in enumerate([(13,14,15),(19,20,21)]):
  swing,abd,flex=param[t,side];down=Ry((1 if side==0 else -1)*(np.pi/2-abd-np.radians(deltas[side])));G[u]=Rx(swing)@down;G[e]=Rx(swing-flex)@down;G[h]=G[e];P[e]=P[u]+G[u]@(r.heads[e]-r.heads[u]);P[h]=P[e]+G[e]@(r.heads[h]-r.heads[e])
 V=np.einsum('jab,njb->na',G,cf)+r.weights@P;return G,P,V

def count(v,side,local=False):
 a=BVHTree.FromPolygons(v.tolist(),faces[armfaces[side]].tolist(),all_triangles=True,epsilon=0.);b=BVHTree.FromPolygons(v.tolist(),faces[bodyfaces].tolist(),all_triangles=True,epsilon=0.);pairs=a.overlap(b)
 return sum(1 for i,j in pairs if (local or nonlocal_pair[side][i,j]) and not np.intersect1d(groups[armfaces[side][i]],groups[bodyfaces[j]]).size)
raw=np.zeros((T,2));failed=[];trace=[]
for t in range(T):
 for s in [0,1]:
  def collision(d):dd=raw[t].copy();dd[s]=d;return count(pose(t,dd)[2],s)
  before=collision(0)
  if before:
   lo=0.;hi=None
   for d in range(2,25,2):
    if collision(d)==0:hi=float(d);break
    lo=float(d)
   if hi is None:failed.append([t,s]);raw[t,s]=24.
   else:
    for _ in range(3):
     mid=(lo+hi)/2
     if collision(mid)==0:hi=mid
     else:lo=mid
    raw[t,s]=hi+1.
  trace.append(dict(frame=t,side=s,before=before,delta=float(raw[t,s])))
 if t%8==0:print('frame',t,'delta',raw[t].tolist(),flush=True)
delta=raw.copy()
for _ in range(3):
 sm=(np.pad(delta,((1,1),(0,0)),mode='edge')[:-2]+2*delta+np.pad(delta,((1,1),(0,0)),mode='edge')[2:])/4;delta=np.maximum(delta,sm)
G=[];P=[];after=[]
for t in range(T):
 g,p,v=pose(t,delta[t]);G.append(g);P.append(p);after.append(dict(frame=t,nonlocal_counts=[count(v,s)for s in[0,1]],all_counts=[count(v,s,True)for s in[0,1]]))
z={k:v.copy()for k,v in base.items()};z.update(R=np.stack(G),position=np.stack(P));z['local']=z['R'].copy()
for j,p in enumerate(r.parents):
 if p>=0:z['local'][:,j]=z['R'][:,p].swapaxes(-1,-2)@z['R'][:,j]
np.savez_compressed(OUT/'candidate.npz',**z);shutil.copy2(BASE/'candidate.npz',OUT/'baseline.npz');save(OUT/'fit.json',dict(trace=trace,raw_delta_deg=raw.tolist(),smoothed_delta_deg=delta.tolist(),failed_brackets=failed,after=after));print('Done; max delta',delta.max(0),'remaining nonlocal',sum(sum(x['nonlocal_counts'])for x in after),flush=True)
