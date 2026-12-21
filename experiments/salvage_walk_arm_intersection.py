"""Small arm-abduction correction against the complete body surface envelope."""
from pathlib import Path
import sys,json,shutil
import numpy as np,torch
from scipy.spatial import ConvexHull
from scipy.interpolate import BSpline
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import setup,vertices
from experiments.salvage_goofy_fall import dump,sha
from animagic.stages.ik import axis_angle_to_matrix
OUT=ROOT/'experiments/out/salvage_walk_arm_intersection';BASE=ROOT/'experiments/out/salvage_walk_reattach_arms'

def run():
 assert not (OUT/'candidate.npz').exists();r,cam,m,_=setup();base=dict(np.load(BASE/'candidate.npz'));regions=np.load(OUT/'regions.npz');T=len(base['R']);dom=r.weights.argmax(1);a0=torch.tensor(np.radians(json.loads((BASE/'fit.json').read_text())['parameters_deg']));V=vertices(r,base)
 # Include thigh-weighted overalls and clavicle-weighted torso, but exclude arm faces.
 bodyids=np.unique(r.faces[regions['body_faces']]);bodyids=bodyids[abs(r.verts_arm[bodyids,0])<.24]
 distal=[]
 for s,(u,e,h) in enumerate([(13,14,15),(19,20,21)]):
  direction=r.heads[e]-r.heads[u];direction/=np.linalg.norm(direction);along=(r.verts_arm-r.heads[u])@direction;distal.append(np.flatnonzero(np.isin(dom,[u,e,h])&(along>.075)))
 paths=[Path(__file__),BASE/'candidate.npz',BASE/'fit.json',OUT/'regions.npz',OUT/'baseline-triangle-intersections.json',ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz']
 dump(OUT/'protocol.json',dict(hypothesis='Earlier hull omitted thigh-weighted overalls, allowing real arm/body triangle crossings. Expand body coverage and fit only a small smooth outward arm correction.',budget='One400-step CPU float64 Adam fit lr=.04,17 cubic spline coefficients per side. No sweep.',fixed='Skin,torso/head/pelvis/legs/feet,arm swing and elbow flex. Only arm abduction increases0..25degrees; FK reattaches downstream arm heads.',region='Body faces from frozen actual triangle audit, restricted restabsX<.24; includes thigh/clavicle-weighted body. Arm clearance includes all forearm/hand and distal upperarm beyond.075rig units along rest arm from shoulder. Proximal shoulder attachment excluded from clearance but reported separately in triangle audit.',prior='Convex body envelope with.004rig-unit margin. Minimum outward correction and smoothness; existing source hand placement soft preservation.',validation='Actual skinned nonadjacent arm/body triangle intersection counts, separately overalls and shoulder attachment, at keys and four substeps; source pixel regression, joint/boot preservation, both-view renders.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 planes=[ConvexHull(v[bodyids]).equations for v in V];n=max(map(len,planes));planes=torch.tensor(np.stack([np.pad(p,((0,n-len(p)),(0,0)),mode='edge')for p in planes]));np.savez_compressed(OUT/'expanded-clearance.npz',body_ids=bodyids,near_ids=distal[0],far_ids=distal[1],planes=planes.numpy())
 cf=torch.tensor(r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]));wt=torch.tensor(r.weights);hands=[np.flatnonzero(dom==h)for h in[15,21]];hc=torch.stack([cf[x].mean(0)for x in hands]);hw=torch.stack([wt[x].mean(0)for x in hands]);G0=torch.tensor(base['R']);P0=torch.tensor(base['position']);target=m.project(m.skin(G0,P0,hc,hw)).detach();knots=np.r_[np.zeros(4),np.linspace(0,1,15)[1:-1],np.ones(4)];B=torch.tensor(BSpline.design_matrix(np.linspace(0,1,T),knots,3).toarray());raw=torch.nn.Parameter(torch.full((17,2),-3.));opt=torch.optim.Adam([raw],lr=.04);zero=torch.zeros(T)
 def motion():
  delta=np.radians(25)*torch.sigmoid(B@raw);G=list(G0.unbind(1));P=list(P0.unbind(1))
  for s,(u,e,h)in enumerate([(13,14,15),(19,20,21)]):
   swing,abd,flex=a0[:,s].unbind(-1);abd=abd+delta[:,s];sign=1 if s==0 else -1;down=axis_angle_to_matrix(torch.stack([zero,sign*(np.pi/2-abd),zero],-1));G[u]=axis_angle_to_matrix(torch.stack([swing,zero,zero],-1))@down;G[e]=axis_angle_to_matrix(torch.stack([swing-flex,zero,zero],-1))@down;G[h]=G[e];P[e]=P[u]+(G[u]@(m.heads[e]-m.heads[u])[:,None])[...,0];P[h]=P[e]+(G[e]@(m.heads[h]-m.heads[e])[:,None])[...,0]
  return torch.stack(G,1),torch.stack(P,1),delta
 trace=[]
 for step in range(400):
  opt.zero_grad();G,P,delta=motion();uv=m.project(m.skin(G,P,hc,hw));parts=dict(minimal=(delta/np.radians(10)).square().mean(),placement=.15*((uv-target)/20).square().mean(),smooth=.3*(torch.diff(delta,n=2,dim=0)/np.radians(1)).square().mean());clear=0
  for ids in distal:
   pts=m.skin(G,P,cf[ids],wt[ids]);d=(torch.einsum('tva,tpa->tvp',pts,planes[:,:,:3])+planes[:,None,:,3]).amax(-1);pen=torch.relu(.004-d)/.005;clear=clear+30*pen.square().mean()+10*pen.amax().square()
  parts['clearance']=clear;loss=sum(parts.values());assert torch.isfinite(loss);loss.backward();opt.step()
  if step%100==0:trace.append(dict(step=step,**{k:float(v.detach())for k,v in parts.items()}));print(step,float(loss.detach()),flush=True)
 with torch.no_grad():G,P,delta=motion()
 z={k:v.copy()for k,v in base.items()};z.update(R=G.numpy(),position=P.numpy());z['local']=z['R'].copy()
 for j,p in enumerate(r.parents):
  if p>=0:z['local'][:,j]=z['R'][:,p].swapaxes(-1,-2)@z['R'][:,j]
 np.savez_compressed(OUT/'candidate.npz',**z);shutil.copy2(BASE/'candidate.npz',OUT/'baseline.npz');dump(OUT/'fit.json',dict(trace=trace,abduction_delta_deg=np.degrees(delta.numpy()).tolist(),raw=raw.detach().numpy().tolist(),knots=knots.tolist()));print('delta deg min mean max',np.degrees(delta.numpy()).min(0),np.degrees(delta.numpy()).mean(0),np.degrees(delta.numpy()).max(0))
if __name__=='__main__':run()
