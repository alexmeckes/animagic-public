"""Video-constrained fixed SkinTokens pose solve, with explicit walking priors."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,torch,cv2
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=R/'experiments/out/spider_walk_v2';O=P/'video-guided';temporal='--temporal' in sys.argv;full='--full' in sys.argv or temporal;D=O/('full-temporal' if temporal else ('full' if full else 'probe'));D.mkdir(exist_ok=False);(D/'executed-solver.py').write_text(Path(__file__).read_text())
r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');obsfile=O/('observations-full.npz' if full else 'observations-probe.npz');obs=np.load(obsfile);frames=obs['frames'];F=len(frames);B=r.n_bones;heads=r.heads;parents=r.parents;A=obs['A'];off=obs['offset'];pixscale=np.linalg.norm(A[0]);joints=obs['joints'];xy=obs['xy'];weight=obs['weights'];baseline=np.load(P/'fit/motion.npz');prior=np.load(P/'fit/evaluated.npz')['vertices'][frames]
# Two visible body color centers guide travel, anchored to their frame0 offsets.
def body_centers(f):
 im=np.array(Image.open(P/f'source-frames/{f:04d}.png').convert('RGB'));rr,gg,bb=[im[:,:,i].astype(float) for i in range(3)];purple=(rr>1.3*gg)&(bb>1.2*gg)&(bb>.45*rr)&(rr>45)&(gg<110);orange=(rr>1.3*gg)&(gg>1.4*bb)&(rr>130)&(gg>65);dist=cv2.distanceTransform(orange.astype('uint8'),cv2.DIST_L2,5);core=dist>dist.max()*.55
 return np.array([[np.nonzero(m)[1].mean(),np.nonzero(m)[0].mean()] for m in [purple,core]])
body_joints=[r.bone_names.index('bone_1'),r.bone_names.index('bone_4')];body=np.array([body_centers(int(f)) for f in frames]);body=body-body[0]+heads[body_joints]@A.T+off
xy=np.concatenate([xy,body],axis=1);joints=np.r_[joints,body_joints];weight=np.column_stack([weight,np.ones((F,2))*2]);torch.set_num_threads(4);dtype=torch.float64;t=lambda x:torch.tensor(x,dtype=dtype)
# Rest-pose joint limits are trial-specific priors, not learned anatomy.
limits=np.zeros((B,3));limits[0]=np.deg2rad([6,6,12])
for root in [27,31,35,39,11,15,19,23]:
 for delta,deg in [(0,65),(1,110),(2,100)]:limits[r.bone_names.index(f'bone_{root+delta}')]=np.deg2rad([deg,deg,deg])
active=np.flatnonzero(limits.ravel());u=torch.nn.Parameter(torch.zeros((F,len(active)),dtype=dtype));root=torch.nn.Parameter(torch.zeros((F,3),dtype=dtype));zero_mask=t(np.r_[0,np.ones(F-1)]);hd=t(heads);lim=t(limits.ravel()[active]);at=t(A);ot=t(off);truth=t(xy);wt=t(weight);footidx=np.arange(2,24,3)
# Initialize only horizontal root travel from independently measured source body translation.
root.data[:,:2]=t(np.linalg.solve(A[:,:2],(body[:,1]-body[0,1]).T).T)
prior_q=None;gap_weight=None
if temporal:
 trusted=np.load(O/'probe/motion.npz');prior_q=np.zeros((F,B,3))
 for j in range(B):
  for k in range(3):prior_q[:,j,k]=np.interp(frames,trusted['frames'],trusted['angles'][:,j,k])
 u.data.copy_(t(np.arctanh(np.clip(prior_q.reshape(F,-1)[:,active]/limits.ravel()[active],-.999,.999))))
 gap_weight=np.zeros((F,B,1))
 for leg,root_bone in enumerate([27,31,35,39,11,15,19,23]):
  missing=1-(weight[:,leg*3:leg*3+3]>0).mean(1)
  for delta in range(3):gap_weight[:,r.bone_names.index(f'bone_{root_bone+delta}'),0]=missing
 prior_q=t(prior_q);gap_weight=t(gap_weight)
def fk():
 values=torch.tanh(u)*lim*zero_mask[:,None];flat=torch.zeros((F,B*3),dtype=dtype);flat[:,active]=values;q=flat.reshape(F,B,3);a,b,c=q.unbind(-1);cx,sx=a.cos(),a.sin();cy,sy=b.cos(),b.sin();cz,sz=c.cos(),c.sin();z=torch.zeros_like(a);one=torch.ones_like(a)
 rx=torch.stack([one,z,z,z,cx,-sx,z,sx,cx],-1).reshape(F,B,3,3);ry=torch.stack([cy,z,sy,z,one,z,-sy,z,cy],-1).reshape(F,B,3,3);rz=torch.stack([cz,-sz,z,sz,cz,z,z,z,one],-1).reshape(F,B,3,3);local=rz@ry@rx;rots=[];poses=[]
 for j,p in enumerate(parents):
  if p<0:rots.append(local[:,j]);poses.append(hd[j]+root*zero_mask[:,None])
  else:rots.append(rots[p]@local[:,j]);poses.append(poses[p]+torch.einsum('fij,j->fi',rots[p],hd[j]-hd[p]))
 return q,torch.stack(rots,1),torch.stack(poses,1)
weights=dict(temporal_angle_acceleration=(.0002 if full else 0),temporal_root_acceleration=(.01 if full else 0),source2d=1.,root_height=3.,upright=.02,rotation_prior=.00005,foot_low_height=.05,foot_below_floor=2.,foot_excessive_lift=1.)
protocol=dict(frames=frames.tolist(),iterations=350,representation='Original43-bone SkinTokens hierarchy, offsets, lengths, skin weights and materials unchanged; rotations and root translation only.',observations='Agent-assisted knee/ankle/tip annotations with explicit missing/downweighted points; automatic color-center body displacements. LK failure retained as evidence.',camera='Fixed orthographic camera from initial rendered reference; no per-frame camera fit. Corresponding AI video remains uncalibrated.',priors={'root_rotation_bounds_degrees':[6,6,12],'leg_joint_bounds_degrees':{0:65,1:110,2:100},'fixed_local_torso_and_leaf_rotations':True,'floor_z':0.,'soft_foot_lift_ceiling':.10,'root_height':'soft unchanged-rest height'},loss_weights=weights,limits=['Low lift and upright constraints apply to this walking clip only.','No hard planted-foot assignments: observed stationarity is insufficient.','No rejected dense targets or 3D ActionMesh positions force pose; baseline is comparison only.','These observations are not an automatic landmark benchmark.'],predeclared_gates={'source_p95_pixels':40,'source_p95_reduction':.5,'foot_max_z':.16,'foot_min_z':-.03,'body_tilt_degrees':8,'surface_edge_ratio_p99':1.2},hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [obsfile,P/'source.mp4',P/'skintokens/calibrated/reimported-rig.npz',Path(__file__)]})
protocol['temporal_followup']=dict(enabled=temporal,angle_acceleration=.003 if temporal else .0002,reviewed_pose_prior=.0005 if temporal else 0,missing_chain_prior=.01 if temporal else 0,reason='First full fit chose awkward unobserved poses; use explicit interpolation prior through coverage gaps. Never treat the prior as observed motion.')
(D/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');history=[];start=time.time();opt=torch.optim.LBFGS([u,root],lr=.7,max_iter=350,max_eval=440,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
def closure():
 opt.zero_grad();q,rot,pos=fk();markers=pos[:,joints];pred=markers@at.T+ot;err=((pred-truth)/pixscale).square().sum(-1);feet=markers[:,footidx,2];loss=(err*wt).sum()/wt.sum()+3*root[:,2].square().mean()+.02*q[:,0,:2].square().mean()+.00005*q.square().mean()+.05*(feet-.025).square().mean()+2*torch.relu(-feet).square().mean()+torch.relu(feet-.10).square().mean();
 if full:loss=loss+(.003 if temporal else .0002)*(q[2:]-2*q[1:-1]+q[:-2]).square().mean()+.01*(root[2:]-2*root[1:-1]+root[:-2]).square().mean()
 if temporal:loss=loss+.0005*(q-prior_q).square().mean()+.01*((q-prior_q).square()*gap_weight).mean()
 loss.backward();history.append(float(loss.detach()));return loss
opt.step(closure)
with torch.no_grad():q,rot,pos=fk();q=q.numpy();rot=rot.numpy();pos=pos.numpy()
v=np.zeros((F,len(r.verts_arm),3))
for j in range(B):v+=r.weights[None,:,j,None]*(np.einsum('fij,vj->fvi',rot[:,j],r.verts_arm-heads[j])+pos[:,j,None])
v=r.arm_to_world(v);pred=pos[:,joints]@A.T+off;old=baseline['position'][frames][:,joints]@A.T+off;valid=weight>0;err=np.linalg.norm(pred-xy,axis=-1);olderr=np.linalg.norm(old-xy,axis=-1);feet=pos[:,joints[footidx],2];tilt=np.degrees(np.arccos(np.clip(rot[:,0,2,2],-1,1)));edges=np.unique(np.sort(np.vstack([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);base=np.linalg.norm(r.verts_world[edges[:,0]]-r.verts_world[edges[:,1]],axis=-1);validedge=base>1e-7;edges=edges[validedge];ratios=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/base[validedge]
metrics=dict(source_p95_pixels=float(np.percentile(err[valid],95)),baseline_source_p95_pixels=float(np.percentile(olderr[valid],95)),source_rms_pixels=float(np.sqrt(np.mean(err[valid]**2))),baseline_source_rms_pixels=float(np.sqrt(np.mean(olderr[valid]**2))),per_frame_p95=[float(np.percentile(e[w>0],95)) for e,w in zip(err,weight)],foot_max_z=float(feet.max()),foot_min_z=float(feet.min()),surface_min_z=float(v[:,:,2].min()),max_body_tilt_degrees=float(tilt.max()),edge_ratio_p01_p99=np.quantile(ratios,[.01,.99]).tolist(),edge_ratio_max=float(ratios.max()),seconds=time.time()-start,closure_calls=len(history),fit_data_not_independent_validation=True)
gates=dict(source=metrics['source_p95_pixels']<40 and metrics['source_p95_pixels']<metrics['baseline_source_p95_pixels']*.5,height=feet.max()<.16 and feet.min()>-.03,body=tilt.max()<8,skin=np.quantile(ratios,.99)<1.2);metrics['gates']={k:bool(v) for k,v in gates.items()}
np.savez_compressed(D/'motion.npz',R=rot,position=pos,angles=q,root=root.detach().numpy(),frames=frames,fps=6);np.savez_compressed(D/'evaluated.npz',vertices=v,faces=r.faces,frames=frames,fps=6);np.savez_compressed(D/'projection.npz',xy=xy,predicted=pred,baseline=old,weights=weight,frames=frames,joints=joints);(D/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps(metrics,indent=2))
