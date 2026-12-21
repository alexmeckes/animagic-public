"""Dense patch rotations and screened edge reconstruction on the original mesh."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/raccoon_actionmesh_dense';RAW=ROOT/'experiments/out/raccoon_actionmesh';REG=ROOT/'experiments/out/raccoon_actionmesh_landmarks'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,d):(OUT/n).write_text(json.dumps(d,indent=2)+'\n')
def patches(v0,q,k=64):
 ids=np.zeros((len(q),k),int);dist=np.zeros((len(q),k))
 for sign in [-1,0,1]:
  take=np.flatnonzero(np.where(q[:,0]<-.03,-1,np.where(q[:,0]>.03,1,0))==sign);eligible=np.arange(len(v0)) if sign==0 else np.flatnonzero(v0[:,0]*sign>0)
  d,ix=cKDTree(v0[eligible]).query(q[take],k=k);ids[take]=eligible[ix];dist[take]=d
 sigma=np.maximum(np.median(dist,axis=1),1e-5);w=np.exp(-.5*(dist/sigma[:,None])**2);w/=w.sum(1)[:,None];a=v0[ids];ca=np.einsum('nk,nkj->nj',w,a);return ids,w,a-ca[:,None],ca,dist

def field(v,ids,w,a,ca,x,tr,scale):
 b=v[ids];cb=np.einsum('nk,nkj->nj',w,b);bc=b-cb[:,None];cov=np.einsum('nki,nk,nkj->nij',a,w,bc);u,_,vt=np.linalg.svd(cov);fix=np.tile(np.eye(3),(len(x),1,1));fix[:,2,2]=np.linalg.det(vt.transpose(0,2,1)@u.transpose(0,2,1));R=vt.transpose(0,2,1)@fix@u.transpose(0,2,1)
 raw=np.einsum('nij,nj->ni',R,x-tr-scale*ca)+scale*cb+tr
 residual=np.sqrt(np.einsum('nk,nk->n',w,np.linalg.norm(np.einsum('nij,nkj->nki',R,a)-bc,axis=-1)**2))
 return raw,R,residual

def main():
 OUT.mkdir(exist_ok=True);assert not (OUT/'candidate.npz').exists(),'Preserve completed candidate.';start=time.time();r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');v=np.load(RAW/'output/deformations_vertices.npy');donor=np.load(ROOT/'experiments/out/raccoon_actionmesh_materials/donor-warped.npy');obs=np.load(REG/'observations.npz');scale=float(obs['scale']);tr=r.heads[0]-scale*obs['source_reference'][0]
 _,first,inv=np.unique(np.round(r.verts_arm,6),axis=0,return_index=True,return_inverse=True);x=r.verts_arm[first];q=donor[first];f=inv[r.faces];edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]];face_edges=edges.copy();nn_dist,nn=cKDTree(x).query(x,k=9);pairs=np.column_stack([np.repeat(np.arange(len(x)),8),nn[:,1:].ravel()]);keep=(nn_dist[:,1:].ravel()<.01)&(nn_dist[:,1:].ravel()>1e-8);extra=np.sort(pairs[keep],axis=1);edges=np.unique(np.vstack([edges,extra]),axis=0);aidx,bidx=edges.T;restedge=x[aidx]-x[bidx];length=np.linalg.norm(restedge,axis=1);N=len(x);E=len(edges);lam=.25;spring_weight=np.maximum(1,np.minimum(1000,(.01/np.maximum(length,1e-8))**2))
 inputs=[ROOT/'runs/raccoon-fresh/rig/rig_data.npz',ROOT/'runs/raccoon-fresh/rig/rigged.glb',RAW/'output/deformations_vertices.npy',RAW/'output/deformations_faces.npy',ROOT/'experiments/out/raccoon_actionmesh_materials/donor-warped.npy',REG/'sol-landmarks.json',Path(__file__)]
 save('protocol.json',dict(date='2026-09-16',path='Frozen ActionMesh surface -> dense local motion -> original mesh with original UV/material',hypothesis='Dense surface motion avoids sparse skeletal reduction; rotation-guided edge reconstruction reduces local stretch without erasing stride.',budget='Connectivity repair: first missing seams, then weak uniform links preserved. Inverse-length weighting now ties close boundaries strongly; same dense field and data weight; no inference rerun.',parameters=dict(patch_vertices=64,source_side_threshold=.03,geometry_weld_precision=6,data_weight=lam,edge_weight=1,virtual_seam_neighbor_count=8,virtual_seam_max_distance=.01,spring_weight='max(1,min(1000,(.01/rest_length)^2))',local_transform='weighted proper rigid rotation; stretch omitted',temporal_smoothing=False),gates=dict(edge_log_strain_p95_reduction_min=.30,paw_stride_range_ratio_min=.85,paw_stride_range_ratio_max=1.15,frame_zero_original_max_error=1e-6,global_rigid_control_max_error=1e-6),limits=['Semantic alignment reused from Sol; dense source correspondence still inferred.','Screened edge objective discourages strain but is not a hard volume/contact constraint.','Original first pose is retained; only motion relative to source opening is transferred.','No skeleton on output; original UV seams and vertex count restored after internal geometric weld.','Virtual proximity edges may couple nearby surfaces; inspect limbs and thin appendages.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}))
 ids,w,ac,ca,dist=patches(v[0],q);np.savez_compressed(OUT/'correspondence.npz',indices=ids,weights=w,reference_center=ca,unique_first=first,original_inverse=inv,edges=edges)
 B=coo_matrix((np.r_[np.ones(E),-np.ones(E)],(np.r_[np.arange(E),np.arange(E)],np.r_[aidx,bidx])),shape=(E,N)).tocsc();solver=splu((B.T@diags(spring_weight)@B+diags(np.full(N,lam))).tocsc())
 def solve(raw,R):
  desired=np.einsum('eij,ej->ei',.5*(R[aidx]+R[bidx]),restedge);return solver.solve(B.T@(spring_weight[:,None]*desired)+lam*raw)
 Q=Rotation.from_rotvec([.18,-.12,.08]).as_matrix();shift=np.array([.1,-.2,.3]);craw,cR,_=field(v[0]@Q.T+shift,ids,w,ac,ca,x,tr,scale);cy=solve(craw,cR);expected=(x-tr)@Q.T+tr+scale*shift;control_error=float(abs(cy-expected).max());assert control_error<1e-6
 raws=[];ys=[];res=[]
 for t,frame in enumerate(v):
  raw,R,residual=field(frame,ids,w,ac,ca,x,tr,scale);y=solve(raw,R);raws.append(raw);ys.append(y);res.append(residual);print('DENSE',t+1,'/31',flush=True)
 raws=np.array(raws);ys=np.array(ys);offset=r.verts_arm-x[inv];rawfull=raws[:,inv]+offset;candidate=ys[:,inv]+offset
 opening=float(abs(candidate[0]-r.verts_arm).max());assert opening<1e-6 and np.isfinite(candidate).all()
 np.savez_compressed(OUT/'unconstrained.npz',vertices=rawfull,faces=r.faces,fps=8.)
 np.savez_compressed(OUT/'candidate.npz',vertices=candidate,faces=r.faces,fps=8.)
 np.savez_compressed(OUT/'patch-residuals.npz',rms=np.array(res))
 height=float(np.ptp(r.verts_arm[:,2]));metrics={}
 for name,y in [('unconstrained',raws),('candidate',ys)]:
  ratio=np.linalg.norm(y[:,face_edges[:,0]]-y[:,face_edges[:,1]],axis=-1)/np.linalg.norm(x[face_edges[:,0]]-x[face_edges[:,1]],axis=-1);strain=abs(np.log(np.maximum(ratio,1e-8)));metrics[name]=dict(edge_log_strain_p95=float(np.percentile(strain[1:],95)),edge_length_ratio_p01=float(np.percentile(ratio[1:],1)),edge_length_ratio_p99=float(np.percentile(ratio[1:],99)),min_z=float(y[:,:,2].min()))
 paws={};mapping={'front_left':['bone_19','bone_20'],'front_right':['bone_24','bone_25'],'hind_left':['bone_29','bone_30'],'hind_right':['bone_34','bone_35']}
 for name,bones in mapping.items():
  idx=[r.bone_names.index(n) for n in bones];mask=(r.weights[:,idx].sum(1)>.65)&(r.verts_arm[:,2]<.14);assert mask.sum()>5
  c0=rawfull[:,mask].mean(1);c1=candidate[:,mask].mean(1);range0=np.ptp(c0[:,1]);range1=np.ptp(c1[:,1]);paws[name]=dict(vertices=int(mask.sum()),range_unconstrained=float(range0),range_candidate=float(range1),range_ratio=float(range1/range0),trajectory_displacement_p95_over_height=float(np.percentile(np.linalg.norm(c1-c0,axis=1),95)/height))
 reduction=1-metrics['candidate']['edge_log_strain_p95']/metrics['unconstrained']['edge_log_strain_p95'];passed=bool(reduction>=.30 and all(.85<=a['range_ratio']<=1.15 for a in paws.values()))
 save('metrics.json',dict(metrics=metrics,paws=paws,edge_strain_reduction=float(reduction),bounded_candidate_gates='passed' if passed else 'failed',rigid_control_max_error=control_error,opening_max_error=opening,original_vertex_count=len(r.verts_arm),solver_vertices=N,edges=E,mean_source_anchor_distance=float(np.mean(dist[:,0])),regularization_displacement_p95_over_height=float(np.percentile(np.linalg.norm(candidate-rawfull,axis=-1),95)/height),elapsed_seconds=time.time()-start,limits='Strain and stride gates compare against dense unconstrained field, not true3D accuracy. No contact, surface crossing, loop or skeletal export acceptance.'))
 print('RESULT',passed,'strain reduction',reduction,'paws',{n:p['range_ratio'] for n,p in paws.items()},flush=True)
if __name__=='__main__':main()
