"""One frozen shape-only paw experiment; no temporal or contact correction."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/raccoon_actionmesh_dense';OUT=ROOT/'experiments/out/raccoon_actionmesh_dense_paws'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def rigid(x,y,mask):
 a=x[mask].mean(0);b=y[mask].mean(0);u,_,vt=np.linalg.svd((x[mask]-a).T@(y[mask]-b));fix=np.eye(3);fix[-1,-1]=np.linalg.det(vt.T@u.T);R=vt.T@fix@u.T
 return (x-a)@R.T+b

def main():
 OUT.mkdir(exist_ok=False);r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');data=np.load(BASE/'candidate.npz');v=data['vertices'];x=r.verts_arm;f=r.faces;h=np.ptp(x[:,2]);corr=np.load(BASE/'correspondence.npz');first=corr['unique_first'];inv=corr['original_inverse'];edges=corr['edges'];length=np.linalg.norm(x[first][edges[:,0]]-x[first][edges[:,1]],axis=1);G=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(first),len(first))).tocsr()
 mapping={'front_left':['bone_19','bone_20'],'front_right':['bone_24','bone_25'],'hind_left':['bone_29','bone_30'],'hind_right':['bone_34','bone_35']};masks=[];blends=[]
 for name,bones in mapping.items():
  mask=(r.weights[:,[r.bone_names.index(n) for n in bones]].sum(1)>.65)&(x[:,2]<.14)
  d=dijkstra(G,directed=False,indices=np.unique(inv[mask]),min_only=True)[inv];s=np.clip(d/.08,0,1);blend=1-s*s*(3-2*s);masks.append(mask);blends.append(blend)
 masks=np.array(masks);blends=np.array(blends);assert np.max((blends>0).sum(0))==1,'Paw influence overlap'
 inputs=[BASE/'candidate.npz',BASE/'correspondence.npz',ROOT/'runs/raccoon-fresh/rig/rig_data.npz',ROOT/'runs/raccoon-fresh/rig/rigged.glb',Path(__file__)]
 save('protocol.json',dict(date='2026-09-16',hypothesis='Original rigid distal paw shapes fitted to frozen dense paw motion reduce collapse; geodesic ankle blending limits transition artifacts.',path='Saved video-driven ActionMesh dense hybrid -> local CPU paw shape repair -> original material morph asset',parameters=dict(core='Existing four distal bone-weight >0.65 and rest z<0.14 masks',fit='Proper Kabsch; exact core centroid preservation; no scale',blend='Smoothstep of rest graph distance over 0.08 model units; same seam graph as baseline',temporal_smoothing=False,contact_correction=False),gates=dict(core_strain_reduction_min=.9,centroid_error_max=1e-8,protected_max_error=1e-10,opening_and_rigid_control_error_max=1e-6,transition_strain_p95_ratio_max=1.25,displacement_max_over_height=.15),hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs},limits=['Existing foot orientation and paths remain inferred and may be wrong.','Rigid paws suppress real toe articulation.','No new GPU, SAM, SkinTokens or source generation.','Same saved walk only; no held-out action qualification.']))
 def repair(seq):
  y=seq.copy()
  for t,p in enumerate(seq):
   for mask,blend in zip(masks,blends):y[t]+=blend[:,None]*(rigid(x,p,mask)-p)
  return y
 y=repair(v);protected=blends.sum(0)==0;Q=Rotation.from_rotvec([.3,-.2,.1]).as_matrix();control=x@Q.T+np.array([.2,-.1,.15]);cerr=float(abs(repair(control[None])[0]-control).max());opening=float(abs(y[0]-v[0]).max());paws={};faceedges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1),axis=0);fe=faceedges[np.linalg.norm(x[faceedges[:,0]]-x[faceedges[:,1]],axis=1)>1e-8]
 def strain(seq,edges):return abs(np.log(np.maximum(np.linalg.norm(seq[:,edges[:,0]]-seq[:,edges[:,1]],axis=-1)/np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=-1),1e-10)))
 for name,mask,blend in zip(mapping,masks,blends):
  ce=fe[mask[fe].all(1)];transition=fe[((blend[fe]>0).any(1))&(~mask[fe].all(1))];s0=np.percentile(strain(v[1:],ce),95);s1=np.percentile(strain(y[1:],ce),95);b0=np.percentile(strain(v[1:],transition),95);b1=np.percentile(strain(y[1:],transition),95);c0=v[:,mask].mean(1);c1=y[:,mask].mean(1)
  paws[name]=dict(core_vertices=int(mask.sum()),influenced_vertices=int((blend>0).sum()),core_strain_p95_before=float(s0),core_strain_p95_after=float(s1),core_strain_reduction=float(1-s1/s0),centroid_max_error=float(np.linalg.norm(c1-c0,axis=1).max()),stride_ratio=float(np.ptp(c1[:,1])/np.ptp(c0[:,1])),transition_strain_p95_before=float(b0),transition_strain_p95_after=float(b1),transition_strain_ratio=float(b1/b0))
 protected_error=float(abs(y[:,protected]-v[:,protected]).max());disp=np.linalg.norm(y-v,axis=-1);gates=dict(core_shape=all(p['core_strain_reduction']>=.9 for p in paws.values()),centroids=all(p['centroid_max_error']<1e-8 for p in paws.values()),protected=protected_error<1e-10,controls=max(cerr,opening)<1e-6,transitions=all(p['transition_strain_ratio']<=1.25 for p in paws.values()),displacement=float(disp.max()/h)<=.15)
 np.savez_compressed(OUT/'candidate.npz',vertices=y,faces=f,fps=data['fps']);np.savez_compressed(OUT/'regions.npz',names=np.array(list(mapping)),cores=masks,blends=blends,protected=protected)
 save('metrics.json',dict(paws=paws,gates=gates,technical_status='passed' if all(gates.values()) else 'failed',protected_vertices=int(protected.sum()),protected_max_error=protected_error,opening_max_error=opening,rigid_control_max_error=cerr,displacement_max_over_height=float(disp.max()/h),displacement_p95_over_height=float(np.percentile(disp,95)/h),floor_min_before=float(v[:,:,2].min()),floor_min_after=float(y[:,:,2].min()),limits='Shape-only comparison, no contact accuracy claim; visual review required.'))
 print(json.dumps(json.loads((OUT/'metrics.json').read_text()),indent=2))
if __name__=='__main__':main()
