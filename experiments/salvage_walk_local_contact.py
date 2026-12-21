"""One saved-walk regression of the fixed local-contact method, after its control."""
from pathlib import Path
import json,shutil,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_arm_local_contact import Oracle,dense
import experiments.salvage_arm_contact_control as control
from experiments.salvage_local_triangle_contact import penetration_depth
from experiments.salvage_goofy_fall import dump,sha
OUT=ROOT/'experiments/out/salvage_walk_local_contact'
BASE=ROOT/'experiments/out/salvage_walk_reattach_arms'
CONTROL=ROOT/'experiments/out/salvage_arm_local_contact'
OBS=ROOT/'experiments/out/salvage_walk_arm_clearance/observations.json'

class WalkControl(control.Control):
 def __init__(self):
  super().__init__();self.base=dict(np.load(BASE/'candidate.npz'))
 def motion(self,raw):
  arms,_,a=super().motion(raw)
  G=list(torch.tensor(self.base['R']).unbind(1));P=list(torch.tensor(self.base['position']).unbind(1))
  for u,e,h in [(13,14,15),(19,20,21)]:
   for j in [u,e,h]:G[j]=arms[:,j]
   P[e]=P[u]+(G[u]@(self.m.heads[e]-self.m.heads[u])[:,None])[...,0]
   P[h]=P[e]+(G[e]@(self.m.heads[h]-self.m.heads[e])[:,None])[...,0]
  return torch.stack(G,1),torch.stack(P,1),a
 def save(self,name,raw):
  assert not(OUT/(name+'.npz')).exists()
  with torch.no_grad():G,P,a=self.motion(torch.tensor(raw))
  z={k:v.copy()for k,v in self.base.items()if k not in ['inferred_position','local']}
  z.update(R=G.numpy(),position=P.numpy());z['local']=z['R'].copy()
  for j,p in enumerate(self.r.parents):
   if p>=0:z['local'][:,j]=z['R'][:,p].swapaxes(-1,-2)@z['R'][:,j]
  np.savez_compressed(OUT/(name+'.npz'),**z)
  dump(OUT/(name+'-parameters.json'),dict(raw=raw.tolist(),parameters_deg=np.degrees(a.numpy()).tolist()))

def run():
 # Reuse a fixed method only after its declared contact-control checks pass.
 metrics=json.loads((CONTROL/'metrics.json').read_text())['variants'];fit_control=json.loads((CONTROL/'perturbed_start/fit.json').read_text())
 assert fit_control['selected'] is not None
 assert metrics['perturbed_start']['sides']['near']['visible']['heldout']['mean_px']<=2
 assert max(metrics['correct_start']['protected_surface_max_error'].values())==0
 OUT.mkdir(parents=True,exist_ok=True);assert not(OUT/'protocol.json').exists()
 paths=[Path(__file__),ROOT/'experiments/salvage_arm_local_contact.py',ROOT/'experiments/salvage_local_triangle_contact.py',ROOT/'experiments/salvage_arm_triangle_oracle.py',BASE/'candidate.npz',BASE/'fit.json',OBS,control.RIG/'rig_data.npz',control.RIG/'rigged.glb',control.REGIONS,CONTROL/'metrics.json',CONTROL/'perturbed_start/fit.json',CONTROL/'perturbed_start-triangle-audit.json']
 dump(OUT/'protocol.json',dict(hypothesis='The same finite-triangle correction and strict sampled-crossing gate can remove the saved walk arm/body clipping without losing its source correspondence.',
  path='Local post-inference contact fit. Existing patched SkinTokens rig and saved AI walk. No GPU/fal/skin generation.',
  budget='One500-step Adam fit lr=.02, same localcontact weights/normalization and minimumchange/smoothness as the synthetic control. Audit0/every20steps through500; no tuning or restart.',
  fixed='Saved corrected torso/head/pelvis/legs/feet and shoulder heads; original rig/skin/source/camera/exclusions. Same17cubic controls and four absolute arm DOFs; only arm chains move.',
  observed='Saved near/far hand-region observations; fit confidence1/.6 and original exclusions. Inferred labels/camera/depth remain uncertain; missing observations are failures.',
  contact='Same complete finite triangle axes and refreshed local crossing pairs as control. Full original arm/body regions and adjacency exclusions.253local-SLERP/FK samples for gate; nearest key for subframe gradient. No whole-body containment or continuous-time proof.',
  selection='Only zero actual crossings for both upperarm and forearm/hand on both sides, plus no missing fitting observations. Rank by measured fitting source loss+minimumchange/smooth. No holdout-based selection. Save rawfinal if no eligible checkpoint.',
  acceptance='Contact-only regression: zero crossings in both categories/arms; head and boot surfaces exact; no new observation loss; common visible excluded near/far mean error no worse than baseline plus2px. Both-view visual review also required. Improved clipping alone cannot approve action or fidelity.',
  limits='Known-control contact success is not exact3D recovery or generalized animation quality. No changes to solver defaults; whole action, skin, loop and engine remain separate.',
  hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 c=WalkControl();seed=np.zeros((17,2,4));seed[:,:,:3]=json.loads((BASE/'fit.json').read_text())['raw']
 with torch.no_grad():G,P,_=c.motion(torch.tensor(seed))
 assert abs(G.numpy()-c.base['R']).max()<1e-10 and abs(P.numpy()-c.base['position']).max()<1e-10
 shutil.copy2(BASE/'candidate.npz',OUT/'baseline.npz');shutil.copy2(OBS,OUT/'observations.json')
 folder=OUT/'walk';folder.mkdir();raw=torch.nn.Parameter(torch.tensor(seed));opt=torch.optim.Adam([raw],lr=.02)
 with torch.no_grad():_,_,a0=c.motion(raw)
 obs=[o for o in json.loads(OBS.read_text())if o['split']=='fit'];ti=torch.tensor([o['frame']for o in obs]);si=torch.tensor([o['side']for o in obs]);target=torch.tensor([o['uv']for o in obs]);confidence=torch.tensor([1 if o['side']==0 else .6 for o in obs]);oracle=Oracle();active=set();trace=[];eligible=[]
 try:
  for step in range(501):
   opt.zero_grad();G,P,a=c.motion(raw);V=c.m.skin(G,P,c.cf,c.wt);full=c.m.project(c.m.skin(G,P,c.hc,c.hw));delta=a-a0
   if step%20==0:
    with torch.no_grad():
     v=V.numpy();vis,areas=c.raster.centers(v);offset=torch.tensor(np.nan_to_num(vis-full.numpy()));sample=dense(c,G.numpy(),P.numpy())
    path=folder/f'{step:04d}.npz';np.savez_compressed(path,**sample);audit=oracle.query(path);dump(folder/f'{step:04d}-audit.json',audit)
    counts=[sum(len(row['sides'][s]['pairs'])for row in audit['rows'])for s in [0,1]];active=set()
    for row in audit['rows']:
     key=min(63,int(np.floor(row['frame']/4+.5)))
     for side in row['sides']:active.update((key,af,bf)for af,bf in side['pairs'])
    if active:
     contacts=np.array(sorted(active));ct=torch.tensor(contacts[:,0]);af=torch.tensor(c.r.faces[contacts[:,1]]);bf=torch.tensor(c.r.faces[contacts[:,2]])
    actual=float((((torch.tensor(np.nan_to_num(vis))[ti,si]-target)/20).square().mean(-1)*confidence).mean());missing=int(sum(areas[o['frame'],o['side']]==0 for o in obs));reg=.01*(delta/.2).square().mean()+.1*(torch.diff(delta,n=2,dim=0)/.05).square().mean();rank=actual+float(reg.detach());feasible=sum(counts)==0 and missing==0
    if feasible:eligible.append(dict(step=step,rank=rank))
    np.savez_compressed(folder/f'{step:04d}-key.npz',R=G.detach().numpy(),position=P.detach().numpy(),raw=raw.detach().numpy())
    trace.append(dict(step=step,crossing_pair_samples=counts,active_pairs=len(active),observed_source=actual,missing_observations=missing,rank=rank,eligible=feasible));print(trace[-1],flush=True)
   source=((((full+offset)[ti,si]-target)/20).square().mean(-1)*confidence).mean();change=.01*(delta/.2).square().mean();smooth=.1*(torch.diff(delta,n=2,dim=0)/.05).square().mean()
   if active:
    depth=penetration_depth(V[ct[:,None],af],V[ct[:,None],bf]);pen=depth/.003;contact=8*pen.square().mean()+2*pen.amax().square()
   else:contact=torch.tensor(0.)
   loss=source+contact+change+smooth;assert torch.isfinite(loss)
   if step==500:break
   loss.backward();opt.step()
  selected=min(eligible,key=lambda row:row['rank'])if eligible else None
  dump(OUT/'fit.json',dict(trace=trace,selected=selected,steps=500,final_loss=float(loss.detach())))
  step=selected['step']if selected else 500
  picked=np.load(folder/f'{step:04d}-key.npz');name='candidate'if selected else'rejected';c.save(name,picked['raw'])
  shutil.copy2(folder/f'{step:04d}-audit.json',OUT/'selected-triangle-audit.json')
 finally:
  dump(OUT/'oracle-cache.json',dict(exact_motion_cache_hits=oracle.cache_hits,unique_queries=len(oracle.cache)));oracle.close()

if __name__=='__main__':run()
