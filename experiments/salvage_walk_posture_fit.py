"""One coupled spine/neck recovery with frozen supported pelvis and foot motion."""
from pathlib import Path
import sys,json,shutil
import numpy as np,torch,cv2
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.stages.ik import axis_angle_to_matrix
from experiments.salvage_landmark_fall import Model
from experiments.salvage_h3_region_fit import components
from experiments.salvage_goofy_fall import sha,dump
OUT=ROOT/'experiments/out/salvage_walk_posture_fit';BASE=ROOT/'experiments/out/salvage_walk_crotch_fit';WALK=ROOT/'experiments/out/salvage_walk_first';CHAR=ROOT/'runs/salvage-conditioned-tumble'
ACTIVE=[9,10,11,16]

def setup():
 torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
 r=load_rig(BASE/'rig_data.npz');cam=PinholeCamera.from_blender(json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']);m=Model(r,cam)
 z=np.load(BASE/'candidate.npz');base={k:z[k].copy() for k in z.files};return r,cam,m,base

def vertices(r,z):return np.einsum('tjab,njb->tna',z['R'],r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]))+np.einsum('nj,tja->tna',r.weights,z['position'])

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'candidate.npz').exists(),'Preserve completed trial'
 paths=[Path(__file__),BASE/'candidate.npz',BASE/'rig_data.npz',BASE/'rigged.glb',WALK/'reference.mp4',CHAR/'rig/turnaround/side_high_tracking.png',CHAR/'rig/turnaround/cameras.json',ROOT/'experiments/salvage_walk_arm_clearance.py',ROOT/'experiments/out/salvage_walk_arm_clearance/observations.json']
 dump(OUT/'protocol.json',dict(hypothesis='Persistent waist lean plus opposing chest/neck rotations require a coupled chain fit anchored to the previously supported pelvis, rather than preserving upper-body rotations.',path='Video reconstruction; local CPU post-inference recovery on saved SkinTokens rig and patched weights. No new GPU/SkinTokens/fal run.',budget='One 500-step CPU float64 Adam fit lr=.025,17 cubic spline knots per active rotation axis. No sweep.',fixed='Exact root/pelvis and all leg/foot joint positions and global rotations; fixed patched skin, head global rotation and arm global rotations. Spine/neck global rotations are fit jointly; clavicles follow chest. All upper joint heads are reattached by FK.',observed='Visible head bounding-box center in all selected source frames. Neutral-render calibration removes surface-proxy offset. Previously checked blue near/far hand component centers with lower far confidence. Frame%4==2 excluded from source losses.',prior='Straight walking only: each spine/neck global rotation bounded to20deg forward/back,8deg lateral,10deg yaw in rest axes; near-neutral, smoothly varying chain with coherent adjacent orientation. Neutral clavicle-to-chest rotation. Not suitable for turns/falls. Pelvis is fixed support boundary, not refitted.',balance='Soft lateral upper-body surface-centroid proxy inside boot span plus .05rig-unit allowance. Not mass-weighted COM, dynamics or measured support truth.',unknown='Hidden body depth, exact 3D pose, camera drift, true COM and contacts. Source generation can change geometry. Source same-video exclusions are development checks, not independent truth.',metrics='Signed and peak lateral/forward orientation and joint/surface centerlines, source head/hand errors incl excluded frames, preserved boot mesh, arm clearance and full-mesh/region strain; two-camera visual review. No solver-default promotion.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 r,cam,m,base=setup();T=len(base['R']);G0=torch.tensor(base['R']);P0=torch.tensor(base['position']);dom=r.weights.argmax(1);head=np.flatnonzero(dom==17);hands=[np.flatnonzero(dom==j) for j in [15,21]]
 cf=torch.tensor(r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]));wt=torch.tensor(r.weights)
 regions=[head,*hands];idx=np.r_[head,*hands];headcf=cf[head];headwt=wt[head];handcf=torch.stack([cf[x].mean(0)for x in hands]);handwt=torch.stack([wt[x].mean(0)for x in hands])
 def headcenter(G,P):
  uv=m.project(m.skin(G,P,headcf,headwt));return (uv.amin(1)+uv.amax(1))/2
 def observed(rgb):
  _,masks=components(rgb,'head');y,x=np.where(masks[0]);return np.array([(x.min()+x.max())/2,(y.min()+y.max())/2])
 neutral=cv2.cvtColor(cv2.imread(str(CHAR/'rig/turnaround/side_high_tracking.png')),cv2.COLOR_BGR2RGB)
 identity=torch.eye(3).repeat(1,22,1,1);rest=torch.tensor(r.heads)[None];offset=observed(neutral)-headcenter(identity,rest).numpy()[0]
 cap=cv2.VideoCapture(str(WALK/'reference.mp4'));obs=[]
 while True:
  ok,bgr=cap.read()
  if not ok:break
  obs.append(observed(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
 cap.release();indices=(np.arange(T)*len(obs)/T).astype(int);target=torch.tensor(np.array(obs)[indices]-offset);fit=torch.tensor(np.arange(T)%4!=2)
 handobs=json.loads((ROOT/'experiments/out/salvage_walk_arm_clearance/observations.json').read_text());hh=[o for o in handobs if o['split']=='fit'];ti=torch.tensor([o['frame']for o in hh]);si=torch.tensor([o['side']for o in hh]);ht=torch.tensor([o['uv']for o in hh]);confidence=torch.tensor([1 if o['side']==0 else .35 for o in hh])
 dump(OUT/'observations.json',dict(source_indices=indices.tolist(),head_centers=np.array(obs)[indices].tolist(),neutral_proxy_offset=offset.tolist(),excluded_model_frames=np.flatnonzero(~fit.numpy()).tolist(),hands=handobs))
 n=17;knots=np.r_[np.zeros(4),np.linspace(0,1,n-2)[1:-1],np.ones(4)];basis=torch.tensor(BSpline.design_matrix(np.linspace(0,1,T),knots,3).toarray());raw=torch.nn.Parameter(torch.zeros(n,4,3));bounds=torch.tensor(np.radians([20,8,10]));opt=torch.optim.Adam([raw],lr=.025)
 torso=np.flatnonzero(np.isin(dom,[0,9,10,11,16,17]))[::8];torcf=cf[torso];torwt=wt[torso];bootx=np.stack([base['position'][:,j,0]for j in [3,7]],1);left=torch.tensor(bootx.min(1)-.05);right=torch.tensor(bootx.max(1)+.05)
 def motion():
  rv=torch.einsum('tn,nja->tja',basis,raw).tanh()*bounds;rots=axis_angle_to_matrix(rv);G=list(G0.unbind(1));P=list(P0.unbind(1))
  for k,j in enumerate(ACTIVE):G[j]=rots[:,k]
  G[12]=G[11];G[18]=G[11]
  for j in range(9,22):
   p=r.parents[j];P[j]=P[p]+(G[p]@(m.heads[j]-m.heads[p])[:,None])[...,0]
  return torch.stack(G,1),torch.stack(P,1),rv
 history=[]
 for step in range(500):
  opt.zero_grad();G,P,rv=motion();huv=headcenter(G,P);handsuv=m.project(m.skin(G,P,handcf,handwt));center=m.skin(G,P,torcf,torwt).mean(1)[:,0]
  parts=dict(head=((huv[fit]-target[fit])/20).square().mean(),hands=.25*((((handsuv[ti,si]-ht)/25).square().mean(-1))*confidence).mean(),neutral=.15*(rv/torch.tensor(np.radians([12,5,8]))).square().mean(),chain=.4*((rv[:,1:]-rv[:,:-1])/np.radians(8)).square().mean(),smooth=.08*(torch.diff(rv,n=2,dim=0)/np.radians(1)).square().mean(),support=.3*((torch.relu(left-center)+torch.relu(center-right))/.025).square().mean())
  loss=sum(parts.values());assert torch.isfinite(loss);loss.backward();opt.step()
  if step%100==0:history.append(dict(step=step,**{k:float(v.detach())for k,v in parts.items()}));print(step,float(loss.detach()),flush=True)
 with torch.no_grad():G,P,rv=motion()
 candidate={k:v.copy()for k,v in base.items() if k not in ['local','inferred_position']};candidate.update(R=G.numpy(),position=P.numpy());candidate['local']=candidate['R'].copy()
 for j,p in enumerate(r.parents):
  if p>=0:candidate['local'][:,j]=candidate['R'][:,p].swapaxes(-1,-2)@candidate['R'][:,j]
 np.savez_compressed(OUT/'candidate.npz',**candidate);shutil.copy2(BASE/'candidate.npz',OUT/'baseline.npz');dump(OUT/'fit.json',dict(history=history,rotation_vectors_deg=np.degrees(rv.numpy()).tolist(),knots=knots.tolist(),raw=raw.detach().numpy().tolist()))
 audit()

def audit():
 r,cam,m,base=setup();z=np.load(OUT/'candidate.npz');candidate=dict(z);data=json.loads((OUT/'observations.json').read_text());dom=r.weights.argmax(1);head=np.flatnonzero(dom==17);hands=[np.flatnonzero(dom==j)for j in [15,21]];offset=np.array(data['neutral_proxy_offset']);edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);rest=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);edges,rest=edges[rest>1e-5],rest[rest>1e-5];meshes={};report={}
 def angles(v):
  lat=np.degrees(np.arctan2(v[...,0],v[...,2]));pitch=np.degrees(np.arctan2(-v[...,1],v[...,2]));return dict(lateral_mean=float(lat.mean()),lateral_peak=float(abs(lat).max()),forward_mean=float(pitch.mean()),forward_peak=float(abs(pitch).max()))
 for name,q in [('baseline',base),('candidate',candidate)]:
  V=vertices(r,q);meshes[name]=V;uv=cam.project(V[:,head].reshape(-1,3)).reshape(len(V),len(head),2);pred=(uv.min(1)+uv.max(1))/2+offset;errors=np.linalg.norm(pred-np.array(data['head_centers']),axis=-1);hpred=cam.project(np.stack([V[:,x].mean(1)for x in hands],1).reshape(-1,3)).reshape(len(V),2,2);rows=[dict(**o,error_px=float(np.linalg.norm(hpred[o['frame'],o['side']]-o['uv'])))for o in data['hands']];strain=np.linalg.norm(V[:,edges[:,0]]-V[:,edges[:,1]],axis=-1)/rest;regions={}
  for label,bs in [('whole',range(22)),('torso',[0,9,10,11]),('neck_head',[16,17]),('arms',[12,13,14,15,18,19,20,21]),('crotch',[0,1,5])]:
   s=strain[:,np.isin(dom[edges],list(bs)).any(1)];regions[label]=dict(max=float(s.max()),p99=float(np.percentile(s,99)),min=float(s.min()),p01=float(np.percentile(s,1)))
  posture={r.bone_names[j]:angles(q['R'][:,j,:,2])for j in [0,9,10,11,16,17]}
  posture['waist_to_neck']=angles(q['position'][:,16]-q['position'][:,9]);posture['root_to_head']=angles(q['position'][:,17]-q['position'][:,0]);posture['surface_hip_to_head']=angles(V[:,head].mean(1)-V[:,dom==0].mean(1))
  rates=np.degrees(Rotation.from_matrix((q['R'][1:]@q['R'][:-1].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude()).reshape(len(V)-1,22)*float(q['fps'])
  hs={}
  for s in [0,1]:
   for split in ['fit','heldout']:
    ee=[x['error_px']for x in rows if x['side']==s and x['split']==split];hs[f'{s}_{split}']=dict(mean=float(np.mean(ee)),max=float(max(ee)),n=len(ee))
  mask=np.arange(len(V))%4==2
  report[name]=dict(posture=posture,head_source=dict(fit_mean=float(errors[~mask].mean()),excluded_mean=float(errors[mask].mean()),max=float(errors.max()),per_frame=errors.tolist()),hand_source=hs,strain=regions,angular_speed_max=dict(torso=float(rates[:,ACTIVE].max()),head=float(rates[:,17].max())),boot_min_height=[float(V[:,np.isin(dom,bs),2].min()-r.verts_arm[:,2].min())for bs in [[3,4],[7,8]]])
 boot=np.isin(dom,[3,4,7,8]);delta=meshes['candidate']-meshes['baseline'];checks=dict(lower_rotations_max_error=float(abs(candidate['R'][:,:9]-base['R'][:,:9]).max()),lower_positions_max_error=float(abs(candidate['position'][:,:9]-base['position'][:,:9]).max()),boot_surface_max_error=float(abs(delta[:,boot]).max()),head_rotation_max_error=float(abs(candidate['R'][:,17]-base['R'][:,17]).max()),arm_rotation_max_error=float(abs(candidate['R'][:,[13,14,15,19,20,21]]-base['R'][:,[13,14,15,19,20,21]]).max()),bone_length_max_error=max(float(abs(np.linalg.norm(candidate['position'][:,j]-candidate['position'][:,p],axis=-1)-np.linalg.norm(r.heads[j]-r.heads[p])).max())for j,p in enumerate(r.parents)if p>=0),orthogonality_max_error=float(abs(candidate['R']@candidate['R'].swapaxes(-1,-2)-np.eye(3)).max()),determinant_min=float(np.linalg.det(candidate['R']).min()))
 assert all(checks[k]==0 for k in ['lower_rotations_max_error','lower_positions_max_error','boot_surface_max_error','head_rotation_max_error','arm_rotation_max_error']),checks
 assert checks['bone_length_max_error']<1e-6 and checks['orthogonality_max_error']<1e-6
 dump(OUT/'metrics.json',report);dump(OUT/'preservation.json',checks);print(json.dumps(dict(posture={k:v['posture']for k,v in report.items()},checks=checks),indent=2))
if __name__=='__main__':run()
