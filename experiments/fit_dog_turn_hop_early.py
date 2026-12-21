"""Fit the generated SkinTokens rig to frozen dense motion with fixed weights/lengths."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,torch
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/dog_actionmesh_turn_hop';OUT=BASE/'skeletal';FIT=OUT/'early-fit';FIT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):(FIT/n).write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert not (FIT/'motion.npz').exists(),'Preserve completed fit'
 start=time.time();r=load_rig(OUT/'rig_data.npz');dense=np.load(BASE/'dense/candidate.npz')['vertices'];original=np.load(BASE/'original-mesh.npz')['vertices'];dist,index=cKDTree(original).query(r.verts_world);assert dist.max()<1e-5, f'Transferred rest surface mismatch {dist.max()}'
 frame_ids=np.array(json.loads((BASE/'rig-feasibility-protocol.json').read_text())['early_trial']['native_frame_ids']);dense=dense[frame_ids];targetworld=dense[:,index];Ainv=np.linalg.inv(r.arm_world);target=targetworld@Ainv[:3,:3].T+Ainv[:3,3]
 height=float(np.ptp(original[:,2]));_,first=np.unique(np.round(r.verts_arm,6),axis=0,return_index=True);rng=np.random.default_rng(20260916);ids=np.sort(rng.choice(first,min(3000,len(first)),replace=False));assert np.all(r.weights.sum(1)>.99)
 protocol=dict(date='2026-09-17',hypothesis='SkinTokens-generated anatomical binding can approximate the new turning-hop challenge poses through joint rotations and root translation.',binding='Existing dog SkinTokens skeleton with prior qualification failures retained and corrected four-influence skin from trot; no new binding or action-specific weight edits.',fit=dict(sample_vertices=len(ids),frames=len(frame_ids),fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']),optimizer='CPU torch LBFGS',max_iterations=220,parameterization='Rest-axis local XYZ rotations and root translation, fixed hierarchy offsets and lengths; no scale, child translation, morph residual or temporal filtering.',rotation_prior_weight=1e-6),gates=dict(vertex_p95_over_height_max=.03,paw_center_p95_over_height_max=.03,paw_sampled_spatial_extent_ratio_min=.85,paw_sampled_spatial_extent_ratio_max=1.15,opening_max_error=1e-5),limits=['Spatially unsampled vertices are validation; same action frames used for fitting.','Other actions, anatomical joint limits, contact and target-engine playback remain unqualified.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in [OUT/'rig_data.npz',ROOT/'experiments/out/dog_actionmesh/skintokens/raw_transfer.glb',BASE/'dense/candidate.npz',Path(__file__)]})
 save('protocol.json',protocol)
 torch.set_num_threads(4);dtype=torch.float64
 tensor=lambda x:torch.tensor(x,dtype=dtype)
 heads=tensor(r.heads);parents=r.parents;B=len(parents);F=len(target);H=float(np.ptp(r.verts_arm[:,2]));weights=tensor(r.weights[ids]);coef=weights[:,:,None]*(tensor(r.verts_arm[ids])[:,None,:]-heads[None,:,:]);truth=tensor(target[:,ids]);
 from scipy.spatial.transform import Rotation
 torso=r.weights[:,:3].sum(1)>.8;assert torso.sum()>30
 x=r.verts_arm[torso];xc=x.mean(0);rotation_init=[];translation_init=[]
 for y in target[:,torso]:
  yc=y.mean(0);u,_,vt=np.linalg.svd((x-xc).T@(y-yc));rot=vt.T@u.T
  if np.linalg.det(rot)<0:vt[-1]*=-1;rot=vt.T@u.T
  shift=yc-rot@xc;rotation_init.append(rot);translation_init.append(rot@r.heads[0]+shift-r.heads[0])
 angle_init=np.zeros((F,B,3));angle_init[:,0]=np.unwrap(Rotation.from_matrix(np.array(rotation_init)).as_euler('xyz'),axis=0);angle_init[0]=0;translation_init=np.array(translation_init);translation_init[0]=0
 # Independent rigid control of the initializer, including a large heading change.
 Q=Rotation.from_euler('z',125,degrees=True).as_matrix();move=np.array([.2,-.3,.1]);y=x@Q.T+move;yc=y.mean(0);u,_,vt=np.linalg.svd((x-xc).T@(y-yc));QR=vt.T@u.T;TR=yc-QR@xc;control=float(np.max(np.abs(x@QR.T+TR-y)));assert control<1e-8
 np.savez(FIT/'initialization.npz',angles=angle_init,root=translation_init,frame_indices=frame_ids,torso_vertex_indices=np.flatnonzero(torso),rigid_control_max_error=control)
 angles=torch.tensor(angle_init,dtype=dtype,requires_grad=True);root=torch.tensor(translation_init,dtype=dtype,requires_grad=True)

 mask=tensor(np.r_[0,np.ones(F-1)])
 def fk():
  q=angles*mask[:,None,None];a,b,c=q.unbind(-1);cx,sx=a.cos(),a.sin();cy,sy=b.cos(),b.sin();cz,sz=c.cos(),c.sin();zero=torch.zeros_like(a);one=torch.ones_like(a)
  rx=torch.stack([one,zero,zero,zero,cx,-sx,zero,sx,cx],-1).reshape(F,B,3,3);ry=torch.stack([cy,zero,sy,zero,one,zero,-sy,zero,cy],-1).reshape(F,B,3,3);rz=torch.stack([cz,-sz,zero,sz,cz,zero,zero,zero,one],-1).reshape(F,B,3,3);local=rz@ry@rx;R=[];P=[]
  for j,p in enumerate(parents):
   if p<0:R.append(local[:,j]);P.append(heads[j]+root*mask[:,None])
   else:R.append(R[p]@local[:,j]);P.append(P[p]+torch.einsum('fij,j->fi',R[p],heads[j]-heads[p]))
  return torch.stack(R,1),torch.stack(P,1)
 opt=torch.optim.LBFGS([angles,root],lr=1,max_iter=220,max_eval=280,history_size=20,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe');history=[]
 def closure():
  opt.zero_grad();R,P=fk();pred=torch.einsum('fbij,vbj->fvi',R,coef)+torch.einsum('vb,fbi->fvi',weights,P);fit=((pred-truth)/H).square().mean();loss=fit+1e-6*angles.square().mean();loss.backward();history.append(float(fit.detach()))
  if len(history)%20==0:print('FIT',len(history),'rms/height',np.sqrt(history[-1]),flush=True)
  return loss
 opt.step(closure)
 with torch.no_grad():
  R,P=fk();R=R.numpy();P=P.numpy()
 y=np.zeros_like(target)
 for j in range(B):y+=r.weights[None,:,j,None]*(np.einsum('fij,vj->fvi',R[:,j],r.verts_arm-r.heads[j])+P[:,j,None,:])
 world=y@r.arm_world[:3,:3].T+r.arm_world[:3,3];err=np.linalg.norm(world-targetworld,axis=-1)/height
 paws={}
 for side,sgn in [('left',1),('right',-1)]:
  for limb,ysign in [('front',-1),('hind',1)]:
   use=(r.verts_world[:,0]*sgn>.025)&(r.verts_world[:,1]*ysign>.06)&(r.verts_world[:,2]<.06);a=targetworld[:,use].mean(1);b=world[:,use].mean(1);ratio=np.linalg.norm(np.ptp(b,axis=0))/max(np.linalg.norm(np.ptp(a,axis=0)),1e-8);paws[f'{limb}_{side}']=dict(vertices=int(use.sum()),center_p95_over_height=float(np.percentile(np.linalg.norm(a-b,axis=1)/height,95)),sampled_spatial_extent_ratio=float(ratio))
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_world[edges[:,0]]-r.verts_world[edges[:,1]],axis=-1);edges=edges[length>1e-7];length=length[length>1e-7]
 strain={}
 for label,v in [('dense',targetworld),('skeletal',world)]:
  ratio=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/length;strain[label]=float(np.percentile(abs(np.log(np.maximum(ratio,1e-8))),95))
 opening=float(np.linalg.norm(world[0]-r.verts_world,axis=1).max());gates=dict(surface=np.percentile(err[1:],95)<=.03,paws=all(p['center_p95_over_height']<=.03 for p in paws.values()),sampled_extent=all(.85<=p['sampled_spatial_extent_ratio']<=1.15 for p in paws.values()),opening=opening<1e-5)
 np.savez_compressed(FIT/'motion.npz',frame_indices=frame_ids,sample_times_seconds=frame_ids/6,R=R,position=P,angles=angles.detach().numpy(),root=root.detach().numpy(),fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']))
 np.savez_compressed(FIT/'evaluated.npz',frame_indices=frame_ids,sample_times_seconds=frame_ids/6,vertices=world,target=targetworld,faces=r.faces,fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']),index=index)
 report=dict(frame_indices=frame_ids.tolist(),scope='Nonuniform challenge poses only; not a continuous animation',initialization='Proper rigid torso fit seeds global root; local joints start at rest',technical_status='passed' if all(gates.values()) else 'failed',gates={k:bool(v) for k,v in gates.items()},bones=B,vertices=len(r.verts_arm),surface_error_over_height=dict(rms=float(np.sqrt(np.mean(err[1:]**2))),p95=float(np.percentile(err[1:],95)),max=float(err.max())),paws=paws,opening_max_error=opening,edge_log_strain_p95=strain,fit_evaluations=len(history),loss_history=history,elapsed_seconds=time.time()-start,limits='No other action or engine acceptance; fixed generated skeleton and skin; no bone scaling or skin editing.')
 save('metrics.json',report);print(json.dumps({k:report[k] for k in ['technical_status','gates','bones','surface_error_over_height','paws','elapsed_seconds']},indent=2),flush=True)
if __name__=='__main__':main()
