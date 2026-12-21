"""One authored contact/loop finishing trial on the unchanged spider SkinTokens rig."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,torch
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'experiments')]
from animagic.rig import load_rig
from spider_geometry import foot_regions
P=R/'experiments/out/spider_walk_v2';B=P/'video-guided/agent-finish/refined';D=P/'game-walk';D.mkdir(exist_ok=False);(D/'executed-solver.py').write_text(Path(__file__).read_text());start=time.time()
r=load_rig(B/'skintokens/calibrated/reimported-rig.npz');a=np.load(B/'fit/motion.npz');names,masks,centers=foot_regions(r.verts_world,r.faces);sole=[]
for mask in masks:
 ix=np.flatnonzero(mask);unique={tuple(np.round(r.verts_world[j],6)):j for j in ix};ix=np.array(list(unique.values()));sole.append(ix[np.argsort(r.verts_world[ix,2])[:3]])
sole=np.array(sole);groundix=np.flatnonzero(masks.any(0));allix=np.unique(np.r_[groundix,sole.ravel()]);solemap=np.searchsorted(allix,sole);startframe,endframe=16,27;duration=(endframe-startframe)/6;fps=30;N=round(duration*fps);phase=np.arange(N)/N;native=np.arange(startframe,endframe);srcphase=(native-startframe)/(endframe-startframe)
# Smooth periodic reference (three harmonics). Complete closure is built into this representation.
def basis(ph):return np.column_stack([np.ones(len(ph))]+[f(2*np.pi*k*ph) for k in range(1,4) for f in [np.cos,np.sin]])
coef=np.linalg.lstsq(basis(srcphase),a['angles'][native].reshape(len(native),-1),rcond=None)[0];reference=(basis(phase)@coef).reshape(N,r.n_bones,3);reference[:,0]=a['angles'][native,0].mean(0)
# Body-root motion is removed for a reusable in-place cycle; gameplay applies declared speed.
from scipy.spatial.transform import Rotation
heads=r.heads;parents=r.parents
def fk_np(q):
 local=Rotation.from_euler('xyz',q.reshape(-1,3)).as_matrix().reshape(len(q),r.n_bones,3,3);rot=np.empty_like(local);pos=np.zeros((len(q),r.n_bones,3))
 for j,p in enumerate(parents):
  if p<0:rot[:,j]=local[:,j];pos[:,j]=heads[j]
  else:rot[:,j]=rot[:,p]@local[:,j];pos[:,j]=pos[:,p]+np.einsum('fij,j->fi',rot[:,p],heads[j]-heads[p])
 return rot,pos
rr,pp=fk_np(reference)
def skin_np(rot,pos,ix):
 out=np.zeros((len(rot),len(ix),3))
 for j in range(r.n_bones):out+=r.weights[ix,j][None,:,None]*(np.einsum('fij,vj->fvi',rot[:,j],r.verts_arm[ix]-heads[j])+pos[:,j,None])
 return out
rawsole=skin_np(rr,pp,sole.ravel()).reshape(N,8,3,3).mean(2);phase_start=np.argmin(rawsole[:,:,1],axis=0)/N;duty=.6;stride=float(np.median(np.ptp(rawsole[:,:,1],axis=0)));speed=stride/(duty*duration);center=(rawsole.min(0)+rawsole.max(0))/2;legphase=(phase[:,None]-phase_start[None])%1;stance=legphase<duty;u=legphase/duty;s=(legphase-duty)/(1-duty);target=np.zeros((N,8,3));target[:,:,0]=center[None,:,0];target[:,:,1]=center[None,:,1]+np.where(stance,stride*(u-.5),stride*(.5-s+(1/(1-duty))*0))
# Quintic Hermite swing returns the toe while matching stance velocity at both boundaries.
# y(t)=.5 + k*s + a*s^3+b*s^4+c*s^5, k=(1-duty)/duty.
k=(1-duty)/duty;coeff=np.linalg.solve(np.array([[1,1,1],[3,4,5],[6,12,20]],float),np.array([-1-k,0,0]));swing=.5+k*s+coeff[0]*s**3+coeff[1]*s**4+coeff[2]*s**5;target[:,:,1]=center[None,:,1]+stride*np.where(stance,u-.5,swing);target[:,:,2]=.002+np.where(stance,0,.055*np.sin(np.pi*np.clip(s,0,1))**2)
# Preserve the small sole triangle's rest offsets so stance patches remain planted and level.
restsole=r.verts_arm[sole];offsets=restsole-restsole.mean(1)[:,None];goals=target[:,:,None]+offsets[None]
protocol=dict(started_unix=start,source_frames=[startframe,endframe],source_fps=6,cycle_seconds=duration,native_cycle_samples=N,fit_fps=fps,speed_units_per_second=speed,stride=stride,stance_fraction=duty,stance_start_phase=phase_start.tolist(),support_count_min=int(stance.sum(1).min()),representation='Same original mesh and calibrated43-bone SkinTokens rig, bone-only in-place cycle.',observed='Source-derived broad stepping pattern and near-repeat poses; prior agent-corrected motion.',authored='Periodic fit, stance timings from local foot extrema, common stride/speed, level stance sole patches, swing lift. These are gameplay cleanup, not measured source contacts.',budget='One500-iteration contact fit; one targeted follow-up only if a specific review issue warrants it.',gates={'stance_slip_p95_span_per_s':.035,'stance_height_max':.015,'surface_floor_min':-.008,'seam_position_max':1e-5,'edge_ratio_p99_max':1.2,'edge_ratio_max':1.6},hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [B/'fit/motion.npz',B/'skintokens/calibrated/reimported-rig.npz',Path(__file__)]})
(D/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');print(json.dumps(protocol,indent=2),flush=True)
torch.set_num_threads(4);t=lambda x:torch.tensor(x,dtype=torch.float64);hd=t(heads);qref=t(reference);active=np.array([r.bone_names.index(f'bone_{n+k}') for n in [27,31,35,39,11,15,19,23] for k in range(3)]);param=torch.nn.Parameter(torch.zeros((N,len(active),3),dtype=torch.float64));verts=t(r.verts_arm[allix]);weights=t(r.weights[allix]);goal=t(goals);st=t(stance);priorsole=t(rawsole)
def fk():
 q=qref.clone();q[:,active]=q[:,active]+1.2*torch.tanh(param);ax,ay,az=q.unbind(-1);cx,sx=ax.cos(),ax.sin();cy,sy=ay.cos(),ay.sin();cz,sz=az.cos(),az.sin();zero=torch.zeros_like(ax);one=torch.ones_like(ax);rx=torch.stack([one,zero,zero,zero,cx,-sx,zero,sx,cx],-1).reshape(N,r.n_bones,3,3);ry=torch.stack([cy,zero,sy,zero,one,zero,-sy,zero,cy],-1).reshape(N,r.n_bones,3,3);rz=torch.stack([cz,-sz,zero,sz,cz,zero,zero,zero,one],-1).reshape(N,r.n_bones,3,3);local=rz@ry@rx;rots=[];poses=[]
 for j,p in enumerate(parents):
  if p<0:rots.append(local[:,j]);poses.append(hd[j].expand(N,3))
  else:rots.append(rots[p]@local[:,j]);poses.append(poses[p]+torch.einsum('fij,j->fi',rots[p],hd[j]-hd[p]))
 rot=torch.stack(rots,1);pos=torch.stack(poses,1);v=torch.einsum('fbik,vbk,vb->fvi',rot,verts[:,None]-hd[None],weights)+torch.einsum('fbi,vb->fvi',pos,weights)
 return q,rot,pos,v
opt=torch.optim.LBFGS([param],lr=.8,max_iter=500,max_eval=650,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12);history=[]
def closure():
 opt.zero_grad();q,rot,pos,v=fk();patch=v[:,solemap];e=(patch-goal).square().sum(-1).mean(-1);acc=q.roll(1,0)-2*q+q.roll(-1,0);loss=(e*(1+st*7)).mean()+.00008*(q-qref).square().mean()+.02*acc.square().mean()+5*torch.relu(-v[:,:,2]).square().mean();loss.backward();history.append(float(loss.detach()));return loss
opt.step(closure)
with torch.no_grad():q,rot,pos,low=[x.numpy() for x in fk()]
v=skin_np(rot,pos,np.arange(len(r.verts_arm)));patch=v[:,sole];foot=patch.mean(2);world=foot.copy();world[:,:,1]-=speed*np.arange(N)[:,None]/fps;dv=np.diff(world,axis=0)*fps;stable=stance[:-1]&stance[1:];slip=np.linalg.norm(dv,axis=-1)[stable];edges=np.unique(np.sort(np.vstack([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_world[edges[:,0]]-r.verts_world[edges[:,1]],axis=-1);good=length>1e-7;edges=edges[good];ratio=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/length[good];close=lambda x:np.concatenate([x,x[:1]])
metrics=dict(stance_slip_p95=float(np.quantile(slip,.95)),stance_slip_max=float(slip.max()),stance_height_max=float(abs(patch[:,:,:,2][stance]).max()),surface_floor_min=float(v[:,:,2].min()),edge_ratio_p99=float(np.quantile(ratio,.99)),edge_ratio_max=float(ratio.max()),sole_target_p95=float(np.quantile(np.linalg.norm(foot-target,axis=-1),.95)),joint_correction_max_degrees=float(np.degrees(abs(q-reference).max())),seconds=time.time()-start,closure_calls=len(history),seam_position_max=0.,notes='Native periodic contact fit; actual export interpolation and engine travel checked separately.')
metrics['gates']=dict(slip=metrics['stance_slip_p95']<.035,height=metrics['stance_height_max']<.015,floor=metrics['surface_floor_min']>-.008,skin=metrics['edge_ratio_p99']<1.2 and metrics['edge_ratio_max']<1.6)
(D/'fit').mkdir();np.savez_compressed(D/'fit/motion.npz',R=close(rot),position=close(pos),angles=close(q),root=np.zeros((N+1,3)),frames=np.arange(N+1),fps=fps);np.savez_compressed(D/'fit/evaluated.npz',vertices=close(v),faces=r.faces,frames=np.arange(N+1),fps=fps);np.savez_compressed(D/'contact-targets.npz',sole_indices=sole,stance=close(stance),phase=close(legphase),target=close(target),reference_angles=close(reference),reference_vertices=close(skin_np(rr,pp,np.arange(len(r.verts_arm)))),speed=speed,duration=duration,stance_start=phase_start,duty=duty);(D/'fit/metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps(metrics,indent=2))
