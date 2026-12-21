"""Bounded agent finishing on the frozen spider rig; no tracking or recovery rerun."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,torch
from scipy.interpolate import PchipInterpolator
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
P=R/'experiments/out/spider_walk_v2';O=P/'video-guided';D=O/'agent-finish';F=31
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def prepare():
 a=np.load(O/'observations-probe.npz');ev=json.loads((O/'cotracker/evaluation-labels.json').read_text())
 new={4:[[281,400],[236,342],[218,244],[277,175],[425,431],[495,385],[547,299],[520,216]],6:[[282,396],[223,355],[218,240],[278,171],[419,450],[495,382],[550,296],[520,209]],18:[[275,452],[221,391],[202,303],[271,235],[416,491],[484,449],[546,326],[504,291]],26:[[261,531],[228,415],[211,317],None,[426,472],[474,524],[530,407],None]}
 frames=sorted(list(new)+ev['frames']);xy=np.zeros((8,8,2));valid=np.zeros((8,8),bool)
 for k,f in enumerate(frames):
  if f in new:
   for leg,point in enumerate(new[f]):
    if point is not None:xy[k,leg]=np.array(point)*2;valid[k,leg]=True
  else:
   i=ev['frames'].index(f);xy[k]=ev['xy'][i];valid[k]=ev['valid'][i]
 np.savez(D/'corrections.npz',frames=frames,xy=xy,valid=valid)
 log=dict(reviewer='Codex agent',started_unix=time.time(),frames=frames,pose_count=8,valid_tip_count=int(valid.sum()),defects=['Missing observations leave folded feet too extended or in the wrong image position.','Thin-leg pose transitions inherit uncertain foot targets.'],operation='Correct visible source tips; solve existing leg rotations only; interpolate image-space tip guides through reviewed anchors.',observed='Agent-marked visible foot tips at eight correction times, plus the five prior marked poses and rendered opening.',authored='PCHIP foot paths between observed poses, temporal regularization and baseline-relative depth preservation. Hidden tips are not observed.',heldout_change='All four previous CoTracker audit frames are now correction inputs, no longer held-out validation for this animation.',source_xy_1440=xy.tolist(),valid=valid.tolist(),corrections=[dict(frame=f,seconds=f/6,legs=np.flatnonzero(valid[i]).tolist(),kind='source_tip_observation') for i,f in enumerate(frames)])
 dump(D/'correction-log.json',log)
 protocol=dict(hypothesis='Eight agent-selected correction poses and smooth local leg fitting improve distal source fidelity without moving the body or changing the rig.',budget='One350-iteration pose fit; at most one targeted follow-up with a recorded new issue. No parameter sweep.',frozen=['original mesh/materials','calibrated SkinTokens hierarchy and weights','baseline root translation and body rotations','opening pose'],services='Local CPU numerical finishing; Blender/Godot export verification. No tracking, TypeSafe, generation, SkinTokens or remote GPU inference.',gates=dict(corrected_tip_p95_pixels=20,corrected_tip_reduction=.5,edge_ratio_p99_max=1.2,edge_ratio_max=1.6,body_root_max_change=1e-10),limits=['Single-view source does not supply depth or true ground contact.','Interpolated targets are authored guides, not extra observations.','Five-second source retains travel; seamless looping is not requested or claimed for this candidate.'],hashes={str(p):sha(p) for p in [P/'source.mp4',O/'full-temporal/motion.npz',O/'full-temporal/evaluated.npz',P/'skintokens/calibrated/reimported-rig.npz',D/'corrections.npz',O/'observations-probe.npz',O/'observations-full.npz',Path(__file__)]})
 dump(D/'protocol.json',protocol)
def fit():
 followup='--followup' in sys.argv
 start=time.time();out=(D/'refined/fit' if followup else D/'fit');out.mkdir(exist_ok=False);(out/'executed-solver.py').write_text(Path(__file__).read_text());r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');base=np.load(D/'fit/motion.npz' if followup else O/'full-temporal/motion.npz');old=np.load(O/'observations-full.npz');anchor=np.load(O/'observations-probe.npz');edit=np.load(D/'corrections.npz');A=old['A'];offset=old['offset'];joints=old['joints'];feet=joints[2::3];scale=np.linalg.norm(A[0]);B=r.n_bones
 observed=np.zeros((F,8,2));known=np.zeros((F,8),bool)
 for i,f in enumerate(anchor['frames']):observed[f]=anchor['xy'][i,2::3];known[f]=anchor['weights'][i,2::3]>0
 for i,f in enumerate(edit['frames']):observed[f,edit['valid'][i]]=edit['xy'][i,edit['valid'][i]];known[f]|=edit['valid'][i]
 if followup:
  check=json.loads((D/'additional-pose-check.json').read_text());observed[22,[0,3]]=np.array(check['xy_1440'][1])[[0,3]];known[22,[0,3]]=True
 guides=np.zeros((F,8,2))
 for j in range(8):
  ix=np.flatnonzero(known[:,j]);guides[:,j]=PchipInterpolator(ix,observed[ix,j],axis=0)(np.arange(F))
 torch.set_num_threads(4);dtype=torch.float64;t=lambda x:torch.tensor(x,dtype=dtype);hd=t(r.heads);qbase=t(base['angles']);root=t(base['root']);parents=r.parents;at=t(A);ot=t(offset);target=t(guides);w=t(np.where(known,2.,.3));active=np.array([r.bone_names.index(f'bone_{n+k}') for n in [27,31,35,39,11,15,19,23] for k in range(3)]);u=torch.nn.Parameter(torch.zeros((F,len(active),3),dtype=dtype));zero=t(np.r_[0,np.ones(F-1)])
 oldw=old['weights'].copy();oldw[:,2::3]=0;wt=t(oldw);truth=t(old['xy']);base_z=t(base['position'][:,feet,2]);opt=torch.optim.LBFGS([u],lr=.7,max_iter=350,max_eval=440,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12);history=[]
 edit_mask=np.ones((F,len(active),1));edit_mask[0]=0
 if followup:
  edit_mask[:]=0;edit_mask[21:23,[0,1,2,9,10,11]]=1
 edit_mask=t(edit_mask)
 def fk():
  delta=.9*torch.tanh(u)*edit_mask;q=qbase.clone();q[:,active]=q[:,active]+delta;a,b,c=q.unbind(-1);cx,sx=a.cos(),a.sin();cy,sy=b.cos(),b.sin();cz,sz=c.cos(),c.sin();z=torch.zeros_like(a);one=torch.ones_like(a)
  rx=torch.stack([one,z,z,z,cx,-sx,z,sx,cx],-1).reshape(F,B,3,3);ry=torch.stack([cy,z,sy,z,one,z,-sy,z,cy],-1).reshape(F,B,3,3);rz=torch.stack([cz,-sz,z,sz,cz,z,z,z,one],-1).reshape(F,B,3,3);local=rz@ry@rx;rots=[];poses=[]
  for j,p in enumerate(parents):
   if p<0:rots.append(local[:,j]);poses.append(hd[j]+root*zero[:,None])
   else:rots.append(rots[p]@local[:,j]);poses.append(poses[p]+torch.einsum('fij,j->fi',rots[p],hd[j]-hd[p]))
  return q,torch.stack(rots,1),torch.stack(poses,1)
 def closure():
  opt.zero_grad();q,rot,pos=fk();pred=pos[:,feet]@at.T+ot;z=pos[:,feet,2];loss=(((pred-target)/scale).square().sum(-1)*w).sum()/w.sum()+.1*((((pos[:,joints]@at.T+ot-truth)/scale).square().sum(-1)*wt).sum()/wt.sum())+.0005*(q-qbase).square().mean()+.006*(q[2:]-2*q[1:-1]+q[:-2]).square().mean()+.2*(z-base_z).square().mean()+2*torch.relu(-z).square().mean()+torch.relu(z-.1).square().mean();loss.backward();history.append(float(loss.detach()));return loss
 opt.step(closure)
 with torch.no_grad():q,rot,pos=[x.numpy() for x in fk()]
 v=np.zeros((F,len(r.verts_arm),3))
 for j in range(B):v+=r.weights[None,:,j,None]*(np.einsum('fij,vj->fvi',rot[:,j],r.verts_arm-r.heads[j])+pos[:,j,None])
 v=r.arm_to_world(v);pred=pos[:,feet]@A.T+offset;before=base['position'][:,feet]@A.T+offset;fr=edit['frames'];valid=edit['valid'];err=np.linalg.norm(pred[fr]-edit['xy'],axis=-1)[valid];olderr=np.linalg.norm(before[fr]-edit['xy'],axis=-1)[valid]
 if followup:
  target22=np.array(check['xy_1440'][1])[[0,3]];err=np.linalg.norm(pred[22,[0,3]]-target22,axis=-1);olderr=np.linalg.norm(before[22,[0,3]]-target22,axis=-1)
 edges=np.unique(np.sort(np.vstack([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_world[edges[:,0]]-r.verts_world[edges[:,1]],axis=-1);good=length>1e-7;edges=edges[good];ratio=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/length[good];unchanged=np.setdiff1d(np.arange(B),active);bodychange=float(np.max(abs(q[:,unchanged]-base['angles'][:,unchanged])))
 metrics=dict(corrected_tip_median_pixels=float(np.median(err)),corrected_tip_p95_pixels=float(np.quantile(err,.95)),baseline_corrected_tip_median_pixels=float(np.median(olderr)),baseline_corrected_tip_p95_pixels=float(np.quantile(olderr,.95)),edge_ratio_p01_p99=np.quantile(ratio,[.01,.99]).tolist(),edge_ratio_max=float(ratio.max()),body_local_rotation_max_change=bodychange,root_translation_max_change=0.,surface_min_z=float(v[:,:,2].min()),foot_z_min_max=[float(pos[:,feet,2].min()),float(pos[:,feet,2].max())],max_leg_rotation_edit_degrees=float(np.degrees(abs(q-base['angles']).max())),seconds=time.time()-start,closure_calls=len(history),validation='Source correction inputs, not held-out accuracy.',gates=dict(tips=bool(np.quantile(err,.95)<20 and np.quantile(err,.95)<np.quantile(olderr,.95)*.5),skin=bool(np.quantile(ratio,.99)<1.2 and ratio.max()<1.6),body_frozen=bodychange<1e-10))
 np.savez_compressed(out/'motion.npz',R=rot,position=pos,angles=q,root=base['root'],frames=np.arange(F),fps=6);np.savez_compressed(out/'evaluated.npz',vertices=v,faces=r.faces,frames=np.arange(F),fps=6);np.savez_compressed(out/'projection.npz',predicted=pred,baseline=before,guides=guides,observed=observed,known=known,frames=np.arange(F));dump(out/'metrics.json',metrics);print(json.dumps(metrics,indent=2))
if __name__=='__main__':{'prepare':prepare,'fit':fit}[sys.argv[1]]()
