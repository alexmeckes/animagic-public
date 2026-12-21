"""Fit the generated SkinTokens rig to frozen dense motion with fixed weights/lengths."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,torch
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/dog_actionmesh_jump';OUT=BASE/'articulated_paws';FIT=OUT/'fit';FIT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):(FIT/n).write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert not (FIT/'motion.npz').exists(),'Preserve completed fit'
 base=np.load(BASE/'skeletal/fit/motion.npz'); original_targetworld=np.load(BASE/'skeletal/fit/evaluated.npz')['target']
 start=time.time();r=load_rig(OUT/'rig_data.npz');dense=np.load(BASE/'dense/candidate.npz')['vertices'];original=np.load(BASE/'original-mesh.npz')['vertices'];dist,index=cKDTree(original).query(r.verts_world);assert dist.max()<1e-5, f'Transferred rest surface mismatch {dist.max()}'
 targetworld=dense[:,index];Ainv=np.linalg.inv(r.arm_world);target=targetworld@Ainv[:3,:3].T+Ainv[:3,3]
 # Replace only distal front-paw fitting targets by their best rigid patch transform.
 x=r.verts_world; targetworld=targetworld.copy(); pawzones=[]
 for side in [1,-1]:
  zone=(x[:,0]*side>.025)&(x[:,1]<-.06); ids=zone&(x[:,2]<.04); pawzones.append(ids); a=x[ids]-x[ids].mean(0)
  alpha=zone*np.clip((.07-x[:,2])/.03,0,1); take=alpha>0
  for frame in range(len(targetworld)):
   b=original_targetworld[frame,ids]; center=b.mean(0); u,_,vt=np.linalg.svd(a.T@(b-center)); flip=np.eye(3);flip[2,2]=np.linalg.det(u@vt); RR=(u@flip@vt).T
   rigid=(x[take]-x[ids].mean(0))@RR.T+center
   targetworld[frame,take]=targetworld[frame,take]*(1-alpha[take,None])+rigid*alpha[take,None]
 target=targetworld@Ainv[:3,:3].T+Ainv[:3,3]
 height=float(np.ptp(original[:,2]));_,first=np.unique(np.round(r.verts_arm,6),axis=0,return_index=True);rng=np.random.default_rng(20260916);ids=np.sort(rng.choice(first,min(3000,len(first)),replace=False));assert np.all(r.weights.sum(1)>.99)
 protocol=dict(date='2026-09-16',hypothesis='Explicit rigid paw targets with greater fitting weight reduce wrist flips amplified by global surface fitting. Only six front-leg joint rotations may change under hard rest-axis bounds; pivot-aligned paw binding is frozen; all other motion exact.',binding='Existing31-bone SkinTokens skeleton; new wrist-owned distal paw, smooth pivot-aligned collar. No mesh edit.',fit=dict(sample_vertices=len(ids),frames=31,fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']),optimizer='CPU torch LBFGS',max_iterations=220,parameterization='Only shoulder/elbow/wrist localXYZ rotations, warm-start original jump. Hard bounds in degrees: shoulders[-90,50]X,+/-30YZ; elbows[-110,20]X,+/-15YZ; wrists+/-70X,+/-15YZ. Toes and other joints frozen. Experimental anatomy prior. Fixed root/all other joint rotations, hierarchy, skin, geometry. Original3000 uniform samples,220iterations. Best rigid distal-paw targets belowZ.04, blending out atZ.07;20x distal fitting weight. No smoothing or ground assumptions.',rotation_prior_weight=1e-6),gates=dict(vertex_p95_over_height_max=.03,paw_center_p95_over_height_max=.03,paw_stride_ratio_min=.85,paw_stride_ratio_max=1.15,opening_max_error=1e-5),limits=['Spatially unsampled vertices are validation; same action frames used for fitting.','Other actions, anatomical joint limits, contact and target-engine playback remain unqualified.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in [OUT/'rig_data.npz',ROOT/'experiments/out/dog_actionmesh/skintokens/raw_transfer.glb',BASE/'dense/candidate.npz',BASE/'skeletal/fit/motion.npz',BASE/'skeletal/fit/evaluated.npz',Path(__file__)]})
 save('protocol.json',protocol)
 torch.set_num_threads(4);dtype=torch.float64
 tensor=lambda x:torch.tensor(x,dtype=dtype)
 heads=tensor(r.heads);parents=r.parents;B=len(parents);F=len(target);H=float(np.ptp(r.verts_arm[:,2]));weights=tensor(r.weights[ids]);coef=weights[:,:,None]*(tensor(r.verts_arm[ids])[:,None,:]-heads[None,:,:]);truth=tensor(target[:,ids]);angles=tensor(base['angles']).requires_grad_();root=tensor(base['root']);frozen=tensor(base['angles']);jointmask=torch.zeros((1,B,1),dtype=dtype);jointmask[:,[r.bone_names.index('bone_'+str(j)) for j in [9,10,11,13,14,15]]]=1;importance=tensor(1+19*((r.verts_world[ids,2]<.04)&(r.verts_world[ids,1]<-.06)&(abs(r.verts_world[ids,0])>.025)))
 # Explicit rest-axis boxes; experimental quadruped limits, not anatomical truth.
 low=np.full((B,3),-180.);high=-low
 for js,lo,hi in [([9,13],[-90,-30,-30],[50,30,30]),([10,14],[-110,-15,-15],[20,15,15]),([11,15],[-70,-15,-15],[70,15,15])]:
  for j in js:low[r.bone_names.index('bone_'+str(j))]=lo;high[r.bone_names.index('bone_'+str(j))]=hi
 mid=tensor(np.deg2rad((low+high)/2));half=tensor(np.deg2rad((high-low)/2));angles=torch.atanh(torch.clamp((frozen-mid)/half,-.999,.999)).detach().requires_grad_()
 decoded=lambda:frozen+(mid+half*angles.tanh()-frozen)*jointmask
 mask=tensor(np.r_[0,np.ones(F-1)])
 def fk():
  q=decoded()*mask[:,None,None];a,b,c=q.unbind(-1);cx,sx=a.cos(),a.sin();cy,sy=b.cos(),b.sin();cz,sz=c.cos(),c.sin();zero=torch.zeros_like(a);one=torch.ones_like(a)
  rx=torch.stack([one,zero,zero,zero,cx,-sx,zero,sx,cx],-1).reshape(F,B,3,3);ry=torch.stack([cy,zero,sy,zero,one,zero,-sy,zero,cy],-1).reshape(F,B,3,3);rz=torch.stack([cz,-sz,zero,sz,cz,zero,zero,zero,one],-1).reshape(F,B,3,3);local=rz@ry@rx;R=[];P=[]
  for j,p in enumerate(parents):
   if p<0:R.append(local[:,j]);P.append(heads[j]+root*mask[:,None])
   else:R.append(R[p]@local[:,j]);P.append(P[p]+torch.einsum('fij,j->fi',R[p],heads[j]-heads[p]))
  return torch.stack(R,1),torch.stack(P,1)
 opt=torch.optim.LBFGS([angles],lr=1,max_iter=220,max_eval=280,history_size=20,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe');history=[]
 def closure():
  opt.zero_grad();R,P=fk();pred=torch.einsum('fbij,vbj->fvi',R,coef)+torch.einsum('vb,fbi->fvi',weights,P);fit=(((pred-truth)/H).square()*importance[None,:,None]).mean();loss=fit+1e-6*((decoded()-frozen)*jointmask).square().mean();loss.backward();history.append(float(fit.detach()))
  if len(history)%20==0:print('FIT',len(history),'rms/height',np.sqrt(history[-1]),flush=True)
  return loss
 opt.step(closure)
 with torch.no_grad():
  R,P=fk();R=R.numpy();P=P.numpy()
 y=np.zeros_like(target)
 for j in range(B):y+=r.weights[None,:,j,None]*(np.einsum('fij,vj->fvi',R[:,j],r.verts_arm-r.heads[j])+P[:,j,None,:])
 world=y@r.arm_world[:3,:3].T+r.arm_world[:3,3];np.savez_compressed(FIT/'rigid-paw-target.npz',vertices=targetworld);targetworld=original_targetworld;err=np.linalg.norm(world-targetworld,axis=-1)/height
 paws={}
 for side,sgn in [('left',1),('right',-1)]:
  for limb,ysign in [('front',-1),('hind',1)]:
   use=(r.verts_world[:,0]*sgn>.025)&(r.verts_world[:,1]*ysign>.06)&(r.verts_world[:,2]<.06);a=targetworld[:,use].mean(1);b=world[:,use].mean(1);ratio=np.ptp(b[:,1])/max(np.ptp(a[:,1]),1e-8);paws[f'{limb}_{side}']=dict(vertices=int(use.sum()),center_p95_over_height=float(np.percentile(np.linalg.norm(a-b,axis=1)/height,95)),stride_ratio=float(ratio))
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_world[edges[:,0]]-r.verts_world[edges[:,1]],axis=-1);edges=edges[length>1e-7];length=length[length>1e-7]
 strain={}
 for label,v in [('dense',targetworld),('skeletal',world)]:
  ratio=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/length;strain[label]=float(np.percentile(abs(np.log(np.maximum(ratio,1e-8))),95))
 opening=float(np.linalg.norm(world[0]-r.verts_world,axis=1).max());gates=dict(surface=np.percentile(err[1:],95)<=.03,paws=all(p['center_p95_over_height']<=.03 for p in paws.values()),stride=all(.85<=p['stride_ratio']<=1.15 for p in paws.values()),opening=opening<1e-5)
 np.savez_compressed(FIT/'motion.npz',R=R,position=P,angles=decoded().detach().numpy(),root=root.detach().numpy(),fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']))
 np.savez_compressed(FIT/'evaluated.npz',vertices=world,target=targetworld,faces=r.faces,fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']),index=index)
 report=dict(technical_status='passed' if all(gates.values()) else 'failed',gates={k:bool(v) for k,v in gates.items()},bones=B,vertices=len(r.verts_arm),surface_error_over_height=dict(rms=float(np.sqrt(np.mean(err[1:]**2))),p95=float(np.percentile(err[1:],95)),max=float(err.max())),paws=paws,opening_max_error=opening,edge_log_strain_p95=strain,fit_evaluations=len(history),protected_joint_policy='Only bone9/10/11/13/14/15 optimized; root and all remaining joints exact',loss_history=history,elapsed_seconds=time.time()-start,limits='No other action or engine acceptance; fixed31-bone skeleton and pivot-aligned paw skin; inferred bend limits. Broad90-degree static probe gate failed slightly; bounded fit does not waive it.')
 save('metrics.json',report);print(json.dumps({k:report[k] for k in ['technical_status','gates','bones','surface_error_over_height','paws','elapsed_seconds']},indent=2),flush=True)
if __name__=='__main__':main()
