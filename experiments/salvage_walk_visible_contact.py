"""One visibility-aware arm fit using local body-surface distances and plane yaw."""
from pathlib import Path
import sys,json,shutil
import numpy as np,torch,trimesh
from scipy.spatial import cKDTree
from scipy.interpolate import BSpline
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import setup,vertices
from experiments.salvage_walk_visibility import HandRaster
from experiments.salvage_goofy_fall import dump,sha
from animagic.stages.ik import axis_angle_to_matrix
OUT=ROOT/'experiments/out/salvage_walk_visible_contact';BASE=ROOT/'experiments/out/salvage_walk_reattach_arms';RIG=ROOT/'experiments/out/salvage_walk_crotch_fit';OBS=ROOT/'experiments/out/salvage_walk_arm_clearance/observations.json'

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not(OUT/'candidate.npz').exists();r,cam,m,_=setup();base=dict(np.load(BASE/'candidate.npz'));T=len(base['R']);dom=r.weights.argmax(1);raster=HandRaster(r,cam);cf=torch.tensor(r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]));wt=torch.tensor(r.weights);hands=[np.flatnonzero(dom==j)for j in[15,21]];hc=torch.stack([cf[x].mean(0)for x in hands]);hw=torch.stack([wt[x].mean(0)for x in hands]);ids=np.flatnonzero(np.isin(dom,[14,15,20,21]))[::2]
 paths=[Path(__file__),BASE/'candidate.npz',BASE/'fit.json',RIG/'rig_data.npz',RIG/'rigged.glb',OBS,ROOT/'experiments/salvage_walk_visibility.py',ROOT/'experiments/out/salvage_walk_visibility/baseline.json',ROOT/'experiments/head_mask_raster.cpp',ROOT/'experiments/out/salvage_head_structure/raster.dylib',ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz']
 dump(OUT/'protocol.json',dict(hypothesis='Whole-hand centroids can hide inside the body and a convex hull overconstrains depth. Fit visible hand centroids with actual nearest body triangles, allowing arm-plane yaw as an additional shoulder degree of freedom.',budget='One500-step CPUfloat64 Adam fit lr=.02;17cubic knots,4DOFperarm. Visibility/nearest surfaces refreshed every20steps. No sweep.',fixed='Previous skin,torso/head/pelvis/legs/feet,shoulder joint heads. Only arm chains move. No new GPU or skin run.',observed='Saved blue hand-region centroids with existing frame%4==2 exclusions. Visible raster centroid uses full-scene depth occlusion; hand faces require2dominant hand vertices. Identity remains inferred.',bundle='Occlusion offsets plus local surface clearance plus +/-45degree globalZarm-plane yaw are tested together; no individual-cause claim.',visibility='Refresh visible-minus-whole projected hand-center offset; stop gradient through visibility. When invisible, use whole centroid as recovery guide, report missing visibility as a failure rather than zeroerror.',contact='Closest points among32nearest body-triangle centroids; outward triangle normals give signed local plane distances. Fixed baseline body mesh, refreshed correspondences. Approximate signed-distance surrogate, independently audited by actual triangle crossings.',prior='Same relaxed arms,flexion,opposite swing; small yaw, temporal smoothness. Applies to straight walk; not recovered depth truth.',evaluation='Actual full-scene visible error/coverage,whole-centroid regression separately,actual triangle crossings at253times,head/boot preservation,mesh strain and both-view visual review.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 G0=torch.tensor(base['R']);P0=torch.tensor(base['position']);regions=np.load(ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz');bodyfaces=r.faces[regions['body_faces']];V0=vertices(r,base);tri=V0[:,bodyfaces];norm=np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=-1,keepdims=True),1e-12);trees=[cKDTree(tr.mean(1))for tr in tri]
 knots=np.r_[np.zeros(4),np.linspace(0,1,15)[1:-1],np.ones(4)];B=torch.tensor(BSpline.design_matrix(np.linspace(0,1,T),knots,3).toarray());seed=np.zeros((17,2,4));seed[:,:,:3]=json.loads((BASE/'fit.json').read_text())['raw'];raw=torch.nn.Parameter(torch.tensor(seed));opt=torch.optim.Adam([raw],lr=.02);zero=torch.zeros(T)
 obs=json.loads(OBS.read_text());fit=[o for o in obs if o['split']=='fit'];ti=torch.tensor([o['frame']for o in fit]);si=torch.tensor([o['side']for o in fit]);target=torch.tensor([o['uv']for o in fit]);conf=torch.tensor([1 if o['side']==0 else .6 for o in fit])
 def motion():
  v=torch.einsum('tn,nsa->tsa',B,raw);swing=.95*v[:,:,0].tanh();abd=.45+.42*v[:,:,1].tanh();flex=.26+.26*v[:,:,2].tanh();yaw=.785*v[:,:,3].tanh();G=list(G0.unbind(1));P=list(P0.unbind(1))
  for s,(u,e,h)in enumerate([(13,14,15),(19,20,21)]):
   sign=1 if s==0 else -1;plane=axis_angle_to_matrix(torch.stack([zero,zero,yaw[:,s]],-1));down=axis_angle_to_matrix(torch.stack([zero,sign*(np.pi/2-abd[:,s]),zero],-1));G[u]=plane@axis_angle_to_matrix(torch.stack([swing[:,s],zero,zero],-1))@down;G[e]=plane@axis_angle_to_matrix(torch.stack([swing[:,s]-flex[:,s],zero,zero],-1))@down;G[h]=G[e];P[e]=P[u]+(G[u]@(m.heads[e]-m.heads[u])[:,None])[...,0];P[h]=P[e]+(G[e]@(m.heads[h]-m.heads[e])[:,None])[...,0]
  return torch.stack(G,1),torch.stack(P,1),torch.stack([swing,abd,flex,yaw],-1)
 trace=[]
 for step in range(500):
  opt.zero_grad();G,P,a=motion();points=m.skin(G,P,cf[ids],wt[ids]);full=m.project(m.skin(G,P,hc,hw))
  if step%20==0:
   with torch.no_grad():V=vertices(r,dict(R=G.numpy(),position=P.numpy()));visible,areas=raster.centers(V);offset=torch.tensor(np.nan_to_num(visible-full.numpy()));nn=[];closest=[]
   arr=points.detach().numpy()
   for t,pts in enumerate(arr):
    _,ix=trees[t].query(pts,k=32);cloud=np.repeat(pts,32,axis=0);cp=trimesh.triangles.closest_point(tri[t,ix.reshape(-1)],cloud).reshape(len(pts),32,3);best=np.linalg.norm(cp-pts[:,None],axis=-1).argmin(1);closest.append(cp[np.arange(len(pts)),best]);nn.append(norm[t,ix[np.arange(len(pts)),best]])
   contacts=torch.tensor(np.stack(closest));normal=torch.tensor(np.stack(nn))
  uv=full+offset;d=((points-contacts)*normal).sum(-1);pen=torch.relu(.003-d)/.015
  parts=dict(source=(((uv[ti,si]-target)/20).square().mean(-1)*conf).mean(),clearance=8*pen.square().mean()+2*pen.amax().square(),opposition=.4*(a[:,:,0].sum(1)/.4).square().mean(),relaxed=.12*((a[:,:,1]-.2)/.2).square().mean(),elbow=.03*((a[:,:,2]-.26)/.26).square().mean(),yaw=.15*(a[:,:,3]/.5).square().mean(),smooth=.1*(torch.diff(a,n=2,dim=0)/.05).square().mean());loss=sum(parts.values());assert torch.isfinite(loss);loss.backward();opt.step()
  if step%100==0:trace.append(dict(step=step,missing_near=int((areas[:,0]==0).sum()),**{k:float(v.detach())for k,v in parts.items()}));print(step,float(loss.detach()),flush=True)
 with torch.no_grad():G,P,a=motion()
 z={k:v.copy()for k,v in base.items()};z.update(R=G.numpy(),position=P.numpy());z['local']=z['R'].copy()
 for j,p in enumerate(r.parents):
  if p>=0:z['local'][:,j]=z['R'][:,p].swapaxes(-1,-2)@z['R'][:,j]
 np.savez_compressed(OUT/'candidate.npz',**z);shutil.copy2(BASE/'candidate.npz',OUT/'baseline.npz');dump(OUT/'fit.json',dict(trace=trace,parameters_deg=np.degrees(a.numpy()).tolist(),raw=raw.detach().numpy().tolist(),knots=knots.tolist()))
if __name__=='__main__':run()
