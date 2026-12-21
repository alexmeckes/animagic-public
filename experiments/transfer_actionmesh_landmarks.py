"""Frozen Sol anatomy -> persistent surface patches -> unchanged original skeleton."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from animagic.pose_decode import decode_joints
from transfer_sam_salvage import skin
OUT=ROOT/'experiments/out/raccoon_actionmesh_landmarks';RAW=ROOT/'experiments/out/raccoon_actionmesh'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(n,d):(OUT/n).write_text(json.dumps(d,indent=2)+'\n')
def rigid(a,b,w):
 w=w/w.sum();ca=w@a;cb=w@b;u,_,vt=np.linalg.svd((a-ca).T@(w[:,None]*(b-cb)));R=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
 return R,cb-R@ca

def track(v,joints,semantics):
 """Rigid local surface patch estimates interior point, robust to outlier vertices.
 Correspondences are frozen at frame zero; never redetect independently per frame.
 """
 T=len(v);points=np.zeros((T,len(joints),3));residual=np.zeros((T,len(joints)));patches=[]
 for j,(point,semantic) in enumerate(zip(joints,semantics)):
  eligible=np.arange(v.shape[1]);side=1 if semantic.startswith('Left') else (-1 if semantic.startswith('Right') else 0)
  if side:eligible=eligible[(v[0,:,0]*side)>0]
  k=min(128 if side else 256,len(eligible));dist,local=cKDTree(v[0,eligible]).query(point,k=k);idx=eligible[local];width=max(float(np.median(dist)),1e-5);base=np.exp(-.5*(dist/width)**2);a=v[0,idx]
  patches.append(dict(bone_index=j,vertex_indices=idx.tolist(),reference_weights=(base/base.sum()).tolist(),surface_distance_min=float(dist.min()),patch_radius=float(dist.max()),side_filter=side))
  for t in range(T):
   b=v[t,idx];w=base.copy()
   for _ in range(4):
    R,tr=rigid(a,b,w);err=np.linalg.norm(a@R.T+tr-b,axis=-1);cut=max(float(np.median(err))*2.5,1e-6);w=base*np.minimum(1,cut/np.maximum(err,1e-8))
   points[t,j]=R@point+tr;residual[t,j]=np.sqrt(np.average(err**2,weights=base))
 return points,residual,patches

def main():
 assert not (OUT/'motion.npz').exists(),'Do not overwrite attempted transfer.'
 ann=json.loads((OUT/'sol-landmarks.json').read_text());r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');byname={a['bone']:a for a in ann['landmarks']};assert set(byname)==set(r.bone_names)
 labels=[byname[n]['semantic'] for n in r.bone_names];J=np.array([byname[n]['xyz'] for n in r.bone_names]);v=np.load(RAW/'output/deformations_vertices.npy');assert J.shape==(36,3) and np.isfinite(J).all()
 for p,n in zip(J,labels):
  if n.startswith('Left'):assert p[0]>0,(n,p)
  if n.startswith('Right'):assert p[0]<0,(n,p)
 inputs=[RAW/'output/deformations_vertices.npy',RAW/'output/deformations_faces.npy',OUT/'sol-landmarks.json',ROOT/'runs/raccoon-fresh/rig/rig_data.npz',ROOT/'runs/raccoon-fresh/rig/rigged.glb',Path(__file__)]
 write('protocol.json',dict(date='2026-09-16',path='Saved nonhuman ActionMesh surface -> Sol landmarks -> original skeleton and skin',hypothesis='One-time model anatomy annotation plus persistent surface patches recovers transferable limb motion without reproducing surface stretching.',model=ann['model'],budget='One native-frame raw transfer, no GPU, no per-frame reannotation, no smoothing, no skin edits or contact solve.',frames=31,fps=8,patch='128 vertices per lateral landmark, 256 per centerline landmark; Gaussian distance weights; four fixed robust rigid-fit iterations per frame; side identity frozen in source reference.',source_axes='Native ActionMesh export axes: X left, Y back, Z up. Same target axis convention; absolute source orientation used.',limitations=['Internal landmark centers and hidden-side identity are model estimates, not ground truth.','Persistent vertex indices do not guarantee anatomical correspondence through collapsed geometry.','Fixed target bone lengths constrain stretch; contacts, twist and existing skin remain possible failures.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}))
 K,residual,patches=track(v,J,labels);write('surface-patches.json',patches)
 # Exact rigid-motion and reference-pose controls for the patch tracker and decoder.
 from scipy.spatial.transform import Rotation
 Q=Rotation.from_rotvec([.17,-.09,.13]).as_matrix();tr=np.array([.3,-.2,.1]);control,_,_=track(np.stack([v[0],v[0]@Q.T+tr]),J,labels);control_error=float(abs(control[1]-(J@Q.T+tr)).max());assert control_error<1e-6
 bind=decode_joints(r.heads,r.parents,r.heads[None]);bind_error=float(abs(bind['position'][0]-r.heads).max());assert bind_error<1e-8
 # One scale from mean leg-chain lengths. Target dimensions remain exact via FK.
 chains=[[18,19,20,21,22],[23,24,25,26,27],[6,7,8,9,10],[11,12,13,14,15]]
 source_lengths=[np.linalg.norm(np.diff(J[c],axis=0),axis=-1).sum() for c in chains];target_lengths=[np.linalg.norm(np.diff(r.heads[c],axis=0),axis=-1).sum() for c in chains];scale=float(np.mean(target_lengths)/np.mean(source_lengths))
 desired=(K-K[:,0,None])*scale+r.heads[0]+(K[:,0]-K[0,0])[:,None]*scale
 decoded=decode_joints(r.heads,r.parents,desired);R=decoded['R'];P=decoded['position'];V=skin(r,R,P);lift=-float(V[0,:,2].min());P[:,:,2]+=lift;V[:,:,2]+=lift;desired[:,:,2]+=lift
 np.savez_compressed(OUT/'motion.npz',R=R,position=P,fps=8.,bone_names=r.bone_names)
 np.savez_compressed(OUT/'observations.npz',source_joints=K,desired=desired,source_reference=J,residual=residual,scale=scale,opening_lift=lift)
 np.savez_compressed(OUT/'geometry.npz',vertices=V,faces=r.faces)
 lengths=np.linalg.norm(P[:,1:]-P[:,r.parents[1:]],axis=-1);rest=np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1);length_error=float(abs(lengths-rest).max());assert length_error<1e-8
 height=float(np.ptp(r.verts_arm[:,2]));jointfit=np.linalg.norm(P-desired,axis=-1)/height
 write('transfer-audit.json',dict(finite=bool(np.isfinite(V).all()),bone_length_max_error=length_error,tracker_rigid_control_max_error=control_error,bind_control_max_error=bind_error,scale=scale,opening_floor_registration=lift,skin='Unchanged original 36-bone SkinTokens rig and weights',source_patch_residual_p95=float(np.percentile(residual,95)),source_patch_residual_max=float(residual.max()),joint_fit_p95_over_target_height=float(np.percentile(jointfit,95)),joint_fit_max_over_target_height=float(jointfit.max()),per_joint_patch_residual_p95={n:float(np.percentile(residual[:,j],95)) for j,n in enumerate(labels)},target_min_z_per_frame=V[:,:,2].min(1).tolist(),limits='Control and bone-length passes do not validate anatomy, contact, source fidelity, twist, hidden side or engine playback.'))
 print('Transfer saved; fixed bone lengths error',length_error,'joint-fit p95/H',np.percentile(jointfit,95))
if __name__=='__main__':main()
