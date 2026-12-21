"""Refit arms on the corrected torso with a conservative 3D body envelope."""
from pathlib import Path
import sys,json,shutil
import numpy as np,torch
from scipy.spatial import ConvexHull
from scipy.interpolate import BSpline
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import setup,vertices
from experiments.salvage_goofy_fall import dump,sha
from animagic.stages.ik import axis_angle_to_matrix
OUT=ROOT/'experiments/out/salvage_walk_full_body_clearance';BASE=ROOT/'experiments/out/salvage_walk_reattach_arms';RIG=ROOT/'experiments/out/salvage_walk_crotch_fit';OBS=ROOT/'experiments/out/salvage_walk_arm_clearance/observations.json';ACTIVE=[13,14,15,19,20,21]

def envelope(r,V):
 regions=np.load(ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz');ids=np.unique(r.faces[regions['body_faces']]);ids=ids[abs(r.verts_arm[ids,0])<.24];planes=[ConvexHull(v[ids]).equations for v in V];n=max(map(len,planes));return np.stack([np.pad(p,((0,n-len(p)),(0,0)),mode='edge')for p in planes])


def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'candidate.npz').exists()
 paths=[Path(__file__),BASE/'fit.json',ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz',BASE/'candidate.npz',RIG/'rig_data.npz',RIG/'rigged.glb',OBS,ROOT/'experiments/out/salvage_walk_arm_clearance/parameters.json']
 dump(OUT/'protocol.json',dict(hypothesis='The old envelope omitted overalls and proximal forearms. Expanding a convex hull or searching only abduction overconstrains the attached upper arm. Refit complete swing/abduction/elbow chains with all forearm and hand vertices against the complete body envelope.',budget='One500-step CPU float64 Adam fit lr=.025,17cubic knots. Seed from previous arm fit. No sweep.',fixed='Skin,torso,head,pelvis,legs,feet and shoulder anchors. Same observed hand coordinates and straight-walk priors.',clearance='Expanded body triangle envelope includes thigh/clavicle-weighted body,restabsX<.24. All forearm/hand vertices tested; .004margin, mean and maximum penalty. Upperarm attachment excluded from loss but audited separately with actual triangles.',evidence='Native-image hand centroids,frame%4==2 excluded; far partial evidence. Geometry body region inferred. Actual triangle audit controls collision conclusions; no global self-intersection-free claim.',reason_for_change='Pure abduction searches required up to25degrees and retained some contacts. Freeing arm swing/elbow lets the forearm route around the belly; local shoulder folds remain a separate deformation defect.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 r,cam,m,_=setup();base=dict(np.load(BASE/'candidate.npz'));G0=torch.tensor(base['R']);P0=torch.tensor(base['position']);T=len(G0);dom=r.weights.argmax(1);cf=torch.tensor(r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None]));wt=torch.tensor(r.weights);hands=[np.flatnonzero(dom==j)for j in [15,21]];hc=torch.stack([cf[x].mean(0)for x in hands]);hw=torch.stack([wt[x].mean(0)for x in hands]);distal=[np.flatnonzero((dom==h)|(dom==e))for e,h in [(14,15),(20,21)]]
 planes=torch.tensor(envelope(r,vertices(r,base)));np.savez_compressed(OUT/'clearance.npz',planes=planes.numpy(),near_ids=distal[0],far_ids=distal[1])
 n=17;k=np.r_[np.zeros(4),np.linspace(0,1,n-2)[1:-1],np.ones(4)];B=BSpline.design_matrix(np.linspace(0,1,T),k,3).toarray();basis=torch.tensor(B);old=json.loads((ROOT/'experiments/out/salvage_walk_arm_clearance/parameters.json').read_text());values=np.stack([np.radians(old[x])for x in ['swing_deg','abduction_deg','elbow_flex_deg']],-1);normalized=(values-np.array([0,.45,.26]))/np.array([.95,.42,.26]);seed=np.arctanh(np.clip(normalized,-.999,.999));raw=torch.nn.Parameter(torch.tensor(json.loads((BASE/'fit.json').read_text())['raw']));opt=torch.optim.Adam([raw],lr=.025)
 obs=json.loads(OBS.read_text());fit=[o for o in obs if o['split']=='fit'];ti=torch.tensor([o['frame']for o in fit]);si=torch.tensor([o['side']for o in fit]);target=torch.tensor([o['uv']for o in fit]);conf=torch.tensor([1 if o['side']==0 else .6 for o in fit]);zero=torch.zeros(T)
 def motion():
  v=torch.einsum('tn,nsa->tsa',basis,raw);swing=.95*v[:,:,0].tanh();abd=.45+.42*v[:,:,1].tanh();flex=.26+.26*v[:,:,2].tanh();G=list(G0.unbind(1));P=list(P0.unbind(1))
  for s,(u,e,h) in enumerate([(13,14,15),(19,20,21)]):
   sign=1 if s==0 else -1;down=axis_angle_to_matrix(torch.stack([zero,sign*(np.pi/2-abd[:,s]),zero],-1));G[u]=axis_angle_to_matrix(torch.stack([swing[:,s],zero,zero],-1))@down;G[e]=axis_angle_to_matrix(torch.stack([swing[:,s]-flex[:,s],zero,zero],-1))@down;G[h]=G[e];P[e]=P[u]+(G[u]@(m.heads[e]-m.heads[u])[:,None])[...,0];P[h]=P[e]+(G[e]@(m.heads[h]-m.heads[e])[:,None])[...,0]
  return torch.stack(G,1),torch.stack(P,1),torch.stack([swing,abd,flex],-1)
 trace=[]
 for step in range(500):
  opt.zero_grad();G,P,a=motion();uv=m.project(m.skin(G,P,hc,hw));parts=dict(source=(((uv[ti,si]-target)/20).square().mean(-1)*conf).mean(),opposition=.4*(a[:,:,0].sum(1)/.4).square().mean(),relaxed=.12*((a[:,:,1]-.2)/.2).square().mean(),elbow=.03*((a[:,:,2]-.26)/.26).square().mean(),smooth=.1*(torch.diff(a,n=2,dim=0)/.05).square().mean())
  clearance=0
  for ids in distal:
   v=m.skin(G,P,cf[ids],wt[ids]);signed=(torch.einsum('tva,tpa->tvp',v,planes[:,:,:3])+planes[:,None,:,3]).amax(-1);pen=torch.relu(.004-signed)/.005;clearance=clearance+30*pen.square().mean()+10*pen.amax().square()
  parts['clearance']=clearance;loss=sum(parts.values());assert torch.isfinite(loss);loss.backward();opt.step()
  if step%100==0:trace.append(dict(step=step,**{k:float(v.detach())for k,v in parts.items()}));print(step,float(loss.detach()),flush=True)
 with torch.no_grad():G,P,a=motion()
 z={k:v.copy()for k,v in base.items()};z.update(R=G.numpy(),position=P.numpy());z['local']=z['R'].copy()
 for j,p in enumerate(r.parents):
  if p>=0:z['local'][:,j]=z['R'][:,p].swapaxes(-1,-2)@z['R'][:,j]
 np.savez_compressed(OUT/'candidate.npz',**z);shutil.copy2(BASE/'candidate.npz',OUT/'baseline.npz');dump(OUT/'fit.json',dict(trace=trace,parameters_deg=np.degrees(a.numpy()).tolist(),raw=raw.detach().numpy().tolist(),knots=k.tolist()));audit()

def audit():
 r,cam,m,_=setup();base=dict(np.load(BASE/'candidate.npz'));z=dict(np.load(OUT/'candidate.npz'));dom=r.weights.argmax(1);obs=json.loads(OBS.read_text());dd=np.load(OUT/'clearance.npz');edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);edges,length=edges[length>1e-5],length[length>1e-5];meshes={};metrics={}
 for name,q in [('baseline',base),('candidate',z)]:
  V=vertices(r,q);meshes[name]=V;planes=envelope(r,V);uv=np.stack([cam.project(V[:,dom==h].mean(1))for h in [15,21]],1);stats={}
  for s,side in enumerate(['near','far']):
   errs={}
   for split in ['fit','heldout']:
    ee=[np.linalg.norm(uv[o['frame'],s]-o['uv'])for o in obs if o['side']==s and o['split']==split];errs[split]=dict(mean=float(np.mean(ee)),max=float(max(ee)),n=len(ee))
   points=V[:,dd[side+'_ids']];signed=(np.einsum('tva,tpa->tvp',points,planes[:,:,:3])+planes[:,None,:,3]).max(-1);stats[side]=dict(source=errs,convex_envelope_worst_inside=float(np.maximum(-signed,0).max()),convex_envelope_inside_vertex_samples=int((signed<0).sum()))
  strain=np.linalg.norm(V[:,edges[:,0]]-V[:,edges[:,1]],axis=-1)/length;arm=np.isin(dom[edges],ACTIVE+[12,18]).any(1);stats['strain']=dict(full_max=float(strain.max()),full_min=float(strain.min()),arm_max=float(strain[:,arm].max()),arm_p99=float(np.percentile(strain[:,arm],99)),arm_min=float(strain[:,arm].min()));metrics[name]=stats
 other=[j for j in range(22)if j not in ACTIVE];fixed=[j for j in range(22)if j not in [14,15,20,21]];checks=dict(protected_rotation_error=float(abs(z['R'][:,other]-base['R'][:,other]).max()),protected_position_error=float(abs(z['position'][:,fixed]-base['position'][:,fixed]).max()),boot_surface_error=float(abs(meshes['candidate'][:,np.isin(dom,[3,4,7,8])]-meshes['baseline'][:,np.isin(dom,[3,4,7,8])]).max()),bone_length_error=max(float(abs(np.linalg.norm(z['position'][:,j]-z['position'][:,p],axis=-1)-np.linalg.norm(r.heads[j]-r.heads[p])).max())for j,p in enumerate(r.parents)if p>=0))
 assert max(checks.values())<1e-10;dump(OUT/'metrics.json',metrics);dump(OUT/'preservation.json',checks);print(json.dumps(metrics,indent=2))
if __name__=='__main__':run()
