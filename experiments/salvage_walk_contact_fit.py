"""One source-guided lower-body fit with physical lengths, sole support and pelvis reach."""
import json,sys
from pathlib import Path
import numpy as np,torch
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.stages.ik import axis_angle_to_matrix
from experiments.salvage_landmark_fall import Model
from experiments.salvage_goofy_fall import dump,sha
OUT=ROOT/'experiments/out/salvage_walk_contact_fit';BASE=ROOT/'experiments/out/salvage_walk_arm_clearance';CHAR=ROOT/'runs/salvage-conditioned-tumble';WALK=ROOT/'experiments/out/salvage_walk_first'
SWINGS=[[(16,32),(54,72),(94,105)],[(34,54),(74,94)]]

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'candidate.npz').exists(),'Preserve completed fit'
 paths=[Path(__file__),BASE/'candidate.npz',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',WALK/'reference.mp4',WALK/'stages.json',CHAR/'rig/turnaround/cameras.json',OUT/'observations-draft.json']
 dump(OUT/'protocol.json',dict(hypothesis='Grounding needs coupled leg and foot rotations plus reachable hip placement; fit source toe surfaces and support phases with fixed bone lengths.',path='Local post-inference recovery on saved SkinTokens rig. No new GPU, SkinTokens, video or memory inference.',observations='Source red/cyan toe component means, checked on a 16-frame montage. Approximate surface correspondence; partial far toe has lower confidence. Native image coordinates. Exclude frame%4==2 from fit.',prior='Agent-inferred swing windows in source frames; sinusoidal 0.025 rig-unit clearance and small heel/toe roll. Straight walking sagittal knee model, small hip abduction, no recovered foot yaw. Level pelvis lateral axis; upper-body global orientations and relative positions preserved, with common waist translation.',swing_windows=SWINGS,pelvis='Original root orientation corrected about world Y to level its X axis; common upper-body translation follows waist; root vertical offset fitted within -0.037..0.013 units. Needed because original L hip height reaches .360 versus leg length .254 and neutral ankle .078.',belt='One fitted shared positive-Y belt speed .03..33 rig units/s, smoothly starts source14..24 and stops96..108. Flat stance material-point velocity should follow belt; this is an inferred treadmill model, not observed world motion.',budget='One 700-step Adam CPU float64 fit lr=.025, 25 cubic B-spline coefficients per DOF. No sweep.',metrics='Source toe fit/heldout error per side; full boot floor, stance gap, swing clearance, sole orientation, material-point belt residual; leg and boot strain; preservation; subframe feasibility.',hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}))
 torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
 r=load_rig(CHAR/'rig/rig_data.npz');camera=PinholeCamera.from_blender(json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']);m=Model(r,camera);z=np.load(BASE/'candidate.npz');base={k:z[k].copy() for k in z.files};T=len(base['R']);fps=float(base['fps']);P0=torch.tensor(base['position']);G0=torch.tensor(base['R']);dom=r.weights.argmax(1);floor=float(r.verts_arm[:,2].min())
 n=25;knots=np.r_[np.zeros(4),np.linspace(0,1,n-2)[1:-1],np.ones(4)];basis=torch.tensor(BSpline.design_matrix(np.linspace(0,1,T),knots,3).toarray());raw=torch.nn.Parameter(torch.zeros(n,9));raw.data[:,2]=-2.;raw.data[:,6]=-2.;belt_raw=torch.nn.Parameter(torch.tensor(-.8));opt=torch.optim.Adam([raw,belt_raw],lr=.025)
 indices=(np.arange(T)*120/T).astype(int);height=np.zeros((T,2));pitch=np.zeros((T,2));stance=np.ones((T,2));core=np.ones((T,2),bool)
 for s,windows in enumerate(SWINGS):
  for start,end in windows:
   u=(indices-start)/(end-start);active=(u>0)&(u<1);height[active,s]=.025*np.sin(np.pi*u[active])**2;pitch[active,s]=.32*np.sin(2*np.pi*u[active]);stance[active,s]=0;core[(indices>=start-4)&(indices<=end+4),s]=False
 height=torch.tensor(height);pitch=torch.tensor(pitch);stance=torch.tensor(stance);core=torch.tensor(core)
 def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
 gate=torch.tensor(smooth((indices-14)/10)*(1-smooth((indices-96)/12)))
 level=np.arctan2(base['R'][:,0,2,0],base['R'][:,0,0,0]);rootG=torch.tensor(Rotation.from_rotvec(level[:,None]*np.array([0,1,0])).as_matrix())@G0[:,0]
 allcf=torch.tensor(r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]));allwt=torch.tensor(r.weights);boots=[np.flatnonzero(np.isin(dom,bs)) for bs in [[3,4],[7,8]]];sole=[ids[r.verts_arm[ids,2]<floor+.012] for ids in boots];toes=[np.flatnonzero(dom==j)for j in[4,8]];patch=[ids[(r.verts_arm[ids,2]<floor+.006)&(r.verts_arm[ids,1]>-.045)&(r.verts_arm[ids,1]<.015)] for ids in boots];assert all(len(x)>0 for x in patch)
 coeff=torch.stack([allcf[ids].mean(0)for ids in toes+patch]);weights=torch.stack([allwt[ids].mean(0)for ids in toes+patch]);obs=json.loads((OUT/'observations-draft.json').read_text());fit=[o for o in obs if o['split']=='fit'];ti=torch.tensor([o['frame']for o in fit]);si=torch.tensor([o['side']for o in fit]);target=torch.tensor([o['uv']for o in fit]);conf=torch.tensor([1. if o['side']==0 else .35 for o in fit]);zero=torch.zeros(T)
 def motion():
  v=basis@raw;dz=-.012+.025*torch.tanh(v[:,8]);P=list(P0.unbind(1));G=list(G0.unbind(1));P[0]=P0[:,0]+torch.stack([zero,zero,dz],-1);G[0]=rootG;newwaist=P[0]+(rootG@(m.heads[9]-m.heads[0])[:,None])[...,0];translation=newwaist-P0[:,9]
  for j in range(9,22):P[j]=P0[:,j]+translation
  params=[]
  for s,(h,k,a,t) in enumerate([(1,2,3,4),(5,6,7,8)]):
   q=v[:,s*4:s*4+4];hip=.95*torch.tanh(q[:,0]);abd=.16*torch.tanh(q[:,1]);knee=.025+1.8*torch.sigmoid(q[:,2]);foot=.52*torch.tanh(q[:,3]);params.append(torch.stack([hip,abd,knee,foot],-1));tilt=axis_angle_to_matrix(torch.stack([zero,abd,zero],-1));G[h]=tilt@axis_angle_to_matrix(torch.stack([hip,zero,zero],-1));G[k]=tilt@axis_angle_to_matrix(torch.stack([hip+knee,zero,zero],-1));G[a]=axis_angle_to_matrix(torch.stack([foot,zero,zero],-1));G[t]=G[a]
   for j in [h,k,a,t]:
    parent=r.parents[j];P[j]=P[parent]+(G[parent]@(m.heads[j]-m.heads[parent])[:,None])[...,0]
  G=torch.stack(G,1);P=torch.stack(P,1);points=m.skin(G,P,coeff,weights);solev=[m.skin(G,P,allcf[ids],allwt[ids]) for ids in sole];return G,P,points,solev,torch.stack(params,1),translation,dz
 losses=[]
 for step in range(700):
  opt.zero_grad();G,P,points,solev,angles,translation,dz=motion();uv=m.project(points[:,:2]);bottom=torch.stack([v[:,:,2].amin(1)-floor for v in solev],1);belt=.03+.3*torch.sigmoid(belt_raw);velocity=torch.diff(points[:,2:],dim=0)*fps;expected=torch.zeros_like(velocity);expected[:,:,1]=belt*(gate[1:]+gate[:-1])[:,None]/2;mask=core[1:]&core[:-1];speedloss=((velocity-expected)/.1).square().sum(-1)[mask].mean()
  parts=dict(source=(((uv[ti,si]-target)/20).square().mean(-1)*conf).mean(),height=8*((bottom-height)/.01).square().mean(),floor=30*(torch.relu(-bottom)/.005).square().mean(),foot=.6*((angles[:,:,3]-pitch)/.25).square().mean(),belt=.3*speedloss,abduction=.08*(angles[:,:,1]/.1).square().mean(),pelvis=.15*(dz/.02).square().mean(),smooth=.08*(torch.diff(raw,n=2,dim=0)).square().mean())
  loss=sum(parts.values());loss.backward();opt.step()
  if step%100==0:losses.append(dict(step=step,**{k:float(v.detach())for k,v in parts.items()}));print('step',step,float(loss.detach()),flush=True)
 with torch.no_grad():G,P,points,solev,angles,translation,dz=motion()
 candidate={k:v.copy()for k,v in base.items()};candidate['R']=G.numpy();candidate['position']=P.numpy();np.savez_compressed(OUT/'baseline.npz',**base);np.savez_compressed(OUT/'candidate.npz',**candidate)
 dump(OUT/'fit.json',dict(loss_history=losses,angles_deg=np.degrees(angles.numpy()).tolist(),raw_coefficients=raw.detach().numpy().tolist(),knots=knots.tolist(),source_indices=indices.tolist(),swing_height_prior=height.numpy().tolist(),stance=stance.numpy().tolist(),stance_core=core.numpy().tolist(),belt_speed=float(.03+.3*torch.sigmoid(belt_raw).detach()),belt_gate=gate.tolist(),root_height_change=dz.tolist(),upper_translation=translation.tolist(),pelvis_level_rotation_deg=np.degrees(level).tolist(),sole_ids=[x.tolist()for x in sole],patch_ids=[x.tolist()for x in patch],observations_sha256=sha(OUT/'observations-draft.json')))
 print('Saved candidate',flush=True)
if __name__=='__main__':run()
