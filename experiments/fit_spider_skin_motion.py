"""Bounded feasibility/full fit of the generated spider skeleton to dense motion."""
from pathlib import Path
import os
import sys,json,time,hashlib
import numpy as np,torch
from scipy.spatial import cKDTree
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')));probe='--probe' in sys.argv;O=P/('fit-probe' if probe else 'fit');O.mkdir(exist_ok=False)
def write(n,d):(O/n).write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');src=np.load(P/'dense/candidate.npz');original=np.load(P/'original-mesh.npz');dist,index=cKDTree(original['vertices']).query(r.verts_world);assert dist.max()<1e-5
case_protocol=json.loads((P/'trial-protocol.json').read_text()) if (P/'trial-protocol.json').exists() else {};frames=np.array(case_protocol.get('probe_frames',[0,5,11,17,23,30])) if probe else np.arange(31);targetworld=src['vertices'][frames][:,index];target=r.world_to_arm(targetworld);feet=np.load(P/'foot-regions.npz');masks=feet['masks'][:,index];height=float(np.ptp(r.verts_world[:,2]));start=time.time()
assert json.loads((P/'dense/review.json').read_text())['fit_decision']=='proceed'
if not probe:assert json.loads((P/'fit-probe/review.json').read_text())['full_fit_decision']=='proceed'
_,first=np.unique(np.round(r.verts_arm,6),axis=0,return_index=True);ids=np.sort(np.random.default_rng(20260919).choice(first,min(1800,int(len(first)*.75)),replace=False));torch.set_num_threads(4);dtype=torch.float64;tensor=lambda x:torch.tensor(x,dtype=dtype)
heads=tensor(r.heads);parents=r.parents;B=r.n_bones;F=len(frames);weights=tensor(r.weights[ids]);coef=weights[:,:,None]*(tensor(r.verts_arm[ids])[:,None,:]-heads[None,:,:]);truth=tensor(target[:,ids]);angles=torch.zeros((F,B,3),dtype=dtype,requires_grad=True);root=torch.zeros((F,3),dtype=dtype,requires_grad=True);mask=tensor(np.r_[0,np.ones(F-1)])
write('protocol.json',dict(frames=frames.tolist(),fps=6,steps=220,sample_vertices=len(ids),total_vertices=len(r.verts_world),representation='Generated SkinTokens skeleton with pre-reviewed contralimb binding calibration; fixed hierarchy, offsets, lengths and weights. Joint rotations/root translation only.',gates=dict(surface_p95_over_height=.04,foot_center_p95_over_span=.025,opening_error=1e-5),limits='Spatially unsampled points are same-motion validation, not unseen motion. Contact and export require later checks.',hashes={str(p.relative_to(R)):sha(p) for p in [P/'dense/candidate.npz',P/'skintokens/calibrated/rigged-spider.glb',P/'skintokens/calibrated/reimported-rig.npz',Path(__file__)]}))
def fk():
 q=angles*mask[:,None,None];a,b,c=q.unbind(-1);cx,sx=a.cos(),a.sin();cy,sy=b.cos(),b.sin();cz,sz=c.cos(),c.sin();z=torch.zeros_like(a);o=torch.ones_like(a)
 rx=torch.stack([o,z,z,z,cx,-sx,z,sx,cx],-1).reshape(F,B,3,3);ry=torch.stack([cy,z,sy,z,o,z,-sy,z,cy],-1).reshape(F,B,3,3);rz=torch.stack([cz,-sz,z,sz,cz,z,z,z,o],-1).reshape(F,B,3,3);local=rz@ry@rx;Rs=[];Ps=[]
 for j,p in enumerate(parents):
  if p<0:Rs.append(local[:,j]);Ps.append(heads[j]+root*mask[:,None])
  else:Rs.append(Rs[p]@local[:,j]);Ps.append(Ps[p]+torch.einsum('fij,j->fi',Rs[p],heads[j]-heads[p]))
 return torch.stack(Rs,1),torch.stack(Ps,1)
opt=torch.optim.LBFGS([angles,root],lr=1,max_iter=220,max_eval=280,history_size=20,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe');history=[]
def closure():
 opt.zero_grad();rot,pos=fk();pred=torch.einsum('fbij,vbj->fvi',rot,coef)+torch.einsum('vb,fbi->fvi',weights,pos);fit=((pred-truth)/height).square().mean();loss=fit+1e-6*angles.square().mean();loss.backward();history.append(float(fit.detach()))
 if len(history)%30==0:print('Fit',len(history),'rms/height',history[-1]**.5,flush=True)
 return loss
opt.step(closure)
with torch.no_grad():rot,pos=fk();rot=rot.numpy();pos=pos.numpy()
y=np.zeros_like(target)
for j in range(B):y+=r.weights[None,:,j,None]*(np.einsum('fij,vj->fvi',rot[:,j],r.verts_arm-r.heads[j])+pos[:,j,None,:])
world=r.arm_to_world(y);err=np.linalg.norm(world-targetworld,axis=-1)/height;foot_errors=[float(np.percentile(np.linalg.norm(world[:,m].mean(1)-targetworld[:,m].mean(1),axis=1),95)) for m in masks];opening=float(np.linalg.norm(world[0]-r.verts_world,axis=1).max());gates=dict(surface=np.percentile(err[1:],95)<=.04,feet=max(foot_errors)<=.025,opening=opening<1e-5)
np.savez_compressed(O/'motion.npz',R=rot,position=pos,angles=angles.detach().numpy(),root=root.detach().numpy(),frames=frames,fps=6);np.savez_compressed(O/'evaluated.npz',vertices=world,target=targetworld,faces=r.faces,frames=frames,fps=6)
report=dict(technical_status='passed' if all(gates.values()) else 'failed',gates={k:bool(v) for k,v in gates.items()},surface_p95_over_height=float(np.percentile(err[1:],95)),foot_center_p95_over_span=foot_errors,opening_max_error=opening,closure_evaluations=len(history),loss_history=history,seconds=time.time()-start)
write('metrics.json',report);print(json.dumps({k:v for k,v in report.items() if k!='loss_history'},indent=2))
