"""Relax the saturated far-leg depth restriction without changing the near leg or torso."""
import json,sys,shutil
from pathlib import Path
import numpy as np,torch
from scipy.interpolate import BSpline
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.camera import PinholeCamera
from animagic.stages.ik import axis_angle_to_matrix
from experiments.salvage_landmark_fall import Model
from experiments.salvage_goofy_fall import dump,sha
OUT=ROOT/'experiments/out/salvage_walk_far_foot';BASE=ROOT/'experiments/out/salvage_walk_contact_fit';CHAR=ROOT/'runs/salvage-conditioned-tumble';WALK=ROOT/'experiments/out/salvage_walk_first'

def run():
 OUT.mkdir(exist_ok=True,parents=True);assert not (OUT/'candidate.npz').exists()
 paths=[Path(__file__),BASE/'candidate.npz',BASE/'fit.json',BASE/'observations-draft.json',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',CHAR/'rig/turnaround/cameras.json']
 dump(OUT/'protocol.json',dict(hypothesis='Far-leg abduction saturates at -9 degrees; source ground-ray toe targets imply a narrower stance. Allow up to 32 degrees inward/outward and fit only the far leg under preserved contact constraints.',budget='One 500-step Adam CPU float64 solve lr=.018, 25 cubic spline coefficients per far-leg DOF.',observed='Frozen red/cyan toe observations and excluded-frame split from contact trial; far target means remain approximate partial surfaces.',fixed='Root, pelvis, near leg, upper body, source, timing, rig and skin. Far thigh/calf/foot/toe only.',priors='Same inferred support windows, heel/toe roll and fitted belt speed; soft .10-unit lateral boot-center separation. Foot yaw and roll remain neutral straight-walk priors.',unknown='3D source depth, precise contacts, generated color-region identity. No new multiview or GPU evidence.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 torch.set_num_threads(2);torch.set_default_dtype(torch.float64);r=load_rig(CHAR/'rig/rig_data.npz');cam=PinholeCamera.from_blender(json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']);m=Model(r,cam);base=np.load(BASE/'candidate.npz');P0=torch.tensor(base['position']);G0=torch.tensor(base['R']);T=len(P0);fps=float(base['fps']);f=json.loads((BASE/'fit.json').read_text());B=torch.tensor(BSpline.design_matrix(np.linspace(0,1,T),f['knots'],3).toarray());angles=np.radians(f['angles_deg'])[:,1];init=np.stack([np.arctanh(np.clip(angles[:,0]/.95,-.999,.999)),np.arctanh(np.clip(angles[:,1]/.56,-.999,.999)),np.log(np.clip((angles[:,2]-.025)/1.8,1e-6,1-1e-6)/(1-np.clip((angles[:,2]-.025)/1.8,1e-6,1-1e-6))),np.arctanh(np.clip(angles[:,3]/.52,-.999,.999))],-1);raw=torch.nn.Parameter(torch.tensor(np.linalg.lstsq(B.numpy(),init,rcond=None)[0]));opt=torch.optim.Adam([raw],lr=.018);dom=r.weights.argmax(1);floor=float(r.verts_arm[:,2].min());cf=torch.tensor(r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]));w=torch.tensor(r.weights);boots=[np.flatnonzero(np.isin(dom,bs))for bs in [[3,4],[7,8]]];groups=[np.flatnonzero(dom==8),np.array(f['patch_ids'][1]),*boots];coeff=torch.stack([cf[ids].mean(0)for ids in groups]);weights=torch.stack([w[ids].mean(0)for ids in groups]);sole=np.array(f['sole_ids'][1]);zero=torch.zeros(T);targetheight=torch.tensor(np.array(f['swing_height_prior'])[:,1]);core=torch.tensor(np.array(f['stance_core'])[:,1]);gate=torch.tensor(f['belt_gate']);original_angles=torch.tensor(angles)
 obs=json.loads((BASE/'observations-draft.json').read_text());fit=[o for o in obs if o['side']==1 and o['split']=='fit'];idx=torch.tensor([o['frame']for o in fit]);target=torch.tensor([o['uv']for o in fit]);pitch=np.zeros(T);indices=np.array(f['source_indices'])
 for start,end in [(34,54),(74,94)]:
  u=(indices-start)/(end-start);active=(u>0)&(u<1);pitch[active]=.32*np.sin(2*np.pi*u[active])
 pitch=torch.tensor(pitch)
 def motion():
  q=B@raw;hip=.95*torch.tanh(q[:,0]);abd=.56*torch.tanh(q[:,1]);knee=.025+1.8*torch.sigmoid(q[:,2]);foot=.52*torch.tanh(q[:,3]);G=list(G0.unbind(1));P=list(P0.unbind(1));tilt=axis_angle_to_matrix(torch.stack([zero,abd,zero],-1));G[5]=tilt@axis_angle_to_matrix(torch.stack([hip,zero,zero],-1));G[6]=tilt@axis_angle_to_matrix(torch.stack([hip+knee,zero,zero],-1));G[7]=axis_angle_to_matrix(torch.stack([foot,zero,zero],-1));G[8]=G[7]
  for j in[6,7,8]:
   p=r.parents[j];P[j]=P[p]+(G[p]@(m.heads[j]-m.heads[p])[:,None])[...,0]
  G=torch.stack(G,1);P=torch.stack(P,1);points=m.skin(G,P,coeff,weights);v=m.skin(G,P,cf[sole],w[sole]);return G,P,points,v,torch.stack([hip,abd,knee,foot],-1)
 trace=[]
 for step in range(500):
  opt.zero_grad();G,P,pts,v,a=motion();uv=m.project(pts[:,0]);h=v[:,:,2].amin(1)-floor;velocity=torch.diff(pts[:,1],dim=0)*fps;expected=torch.zeros_like(velocity);expected[:,1]=f['belt_speed']*(gate[1:]+gate[:-1])/2;valid=core[1:]&core[:-1];gap=pts[:,2,0]-pts[:,3,0]
  parts=dict(source=((uv[idx]-target)/20).square().mean(),height=8*((h-targetheight)/.01).square().mean(),floor=30*(torch.relu(-h)/.005).square().mean(),pitch=.6*((a[:,3]-pitch)/.25).square().mean(),belt=.3*((velocity-expected)/.1).square().sum(-1)[valid].mean(),separation=5*(torch.relu(.10-gap)/.01).square().mean(),prior=.015*((a-original_angles)/.3).square().mean(),smooth=.08*torch.diff(raw,n=2,dim=0).square().mean())
  loss=sum(parts.values());loss.backward();opt.step()
  if step%100==0:trace.append(dict(step=step,**{k:float(v.detach())for k,v in parts.items()}));print(step,float(loss.detach()),flush=True)
 with torch.no_grad():G,P,pts,v,a=motion()
 candidate={k:base[k].copy()for k in base.files};candidate['R']=G.numpy();candidate['position']=P.numpy();np.savez_compressed(OUT/'baseline.npz',**dict(base));np.savez_compressed(OUT/'candidate.npz',**candidate);shutil.copy2(BASE/'observations-draft.json',OUT/'observations-draft.json');newangles=np.array(f['angles_deg']);newangles[:,1]=np.degrees(a.numpy());f.update(angles_deg=newangles.tolist(),upper_translation=np.zeros((T,3)).tolist(),far_fit_trace=trace,far_raw_coefficients=raw.detach().tolist(),inherited_parameters_note='Other contact-fit fields describe the preserved upstream fit, not this far-only optimizer.');dump(OUT/'fit.json',f)
 print('Saved far-leg candidate')
if __name__=='__main__':run()
