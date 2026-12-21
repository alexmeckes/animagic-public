"""One bounded finite-triangle contact repair, two preserved known-motion controls.

Only zero-crossing checkpoints are eligible. All candidates and audits are kept;
ranking uses fitting observations and minimum change, never held-out truth error.
"""
from pathlib import Path
import json,sys,subprocess,shutil,hashlib
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import experiments.salvage_arm_contact_control as control
from experiments.salvage_walk_posture_fit import vertices
from experiments.salvage_goofy_fall import dump,sha
from experiments.salvage_local_triangle_contact import penetration_depth
OUT=ROOT/'experiments/out/salvage_arm_local_contact';BASE=control.OUT

class Oracle:
 def __init__(self):
  self.p=subprocess.Popen(['/Applications/Blender.app/Contents/MacOS/Blender','-b','--python',str(ROOT/'experiments/salvage_arm_triangle_oracle.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
  self.read('ORACLE_READY');self.cache={};self.cache_hits=0
 def read(self,prefix):
  while True:
   line=self.p.stdout.readline()
   if not line:raise RuntimeError('Blender oracle terminated')
   if line.startswith(prefix):return line[len(prefix):].strip()
 def query(self,path):
  z=np.load(path);key=hashlib.sha256(z['R'].tobytes()+z['position'].tobytes()).hexdigest()
  if key in self.cache:
   self.cache_hits+=1;return self.cache[key]
  self.p.stdin.write(json.dumps(dict(path=str(path)))+'\n');self.p.stdin.flush()
  result=json.loads(self.read('ORACLE_RESULT '));assert 'error'not in result,result
  self.cache[key]=result;return result
 def close(self):
  self.p.stdin.write('{"quit":true}\n');self.p.stdin.flush();self.p.wait(timeout=30)

def dense(c,G,P):
 G=np.asarray(G);P=np.asarray(P);L=G.copy();times=np.arange(len(G));q=np.linspace(0,len(G)-1,253)
 for j,p in enumerate(c.r.parents):
  if p>=0:L[:,j]=G[:,p].swapaxes(-1,-2)@G[:,j]
 L=np.stack([Slerp(times,Rotation.from_matrix(L[:,j]))(q).as_matrix()for j in range(22)],1);gg=[];pp=[]
 for j,p in enumerate(c.r.parents):
  if p<0:gg.append(L[:,j]);pp.append(np.stack([np.interp(q,times,P[:,j,k])for k in range(3)],1))
  else:gg.append(gg[p]@L[:,j]);pp.append(pp[p]+np.einsum('tab,b->ta',gg[p],c.r.heads[j]-c.r.heads[p]))
 gg=np.stack(gg,1);pp=np.stack(pp,1);assert abs(pp[::4]-P).max()<1e-10
 return dict(R=gg,position=pp)

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not(OUT/'protocol.json').exists()
 assert json.loads((OUT/'preflight.json').read_text())['saved_character']['truth']['max']<1e-10
 paths=[Path(__file__),ROOT/'experiments/salvage_local_triangle_contact.py',ROOT/'experiments/check_salvage_local_triangle_contact.py',OUT/'preflight.json',ROOT/'experiments/salvage_arm_triangle_oracle.py',ROOT/'experiments/salvage_arm_contact_control.py',BASE/'truth.npz',BASE/'initial.npz',BASE/'observations.json',BASE/'truth-parameters.json',BASE/'initial-parameters.json',control.RIG/'rig_data.npz',control.RIG/'rigged.glb',control.REGIONS]
 dump(OUT/'protocol.json',dict(hypothesis='Finite-triangle separating-axis overlap, refreshed local contacts and an actual-crossing gate repair the diagnosed infinite-plane failure while preserving clear motion.',
  path='Local CPU fitting and Blender oracle on saved patched SkinTokens character. No GPU/fal/rig generation.',
  preflight='Analytic crossing/separate/coplanar fixtures, gradient descent direction, pair symmetry and rigid-transform invariance pass. All2617initial crossing pairs have positive local depth; all evaluate to zero on saved clear truth. Truth is used here only to validate the objective, never as a perturbed-fit target.',
  trials=['correct_start from saved truth','perturbed_start from saved incorrect pose'],
  budget='One500-step Adam fit per start, lr=.02. Full253-sample local-SLERP/FK audit at0 and every20steps through500. Exact motion-byte cache reuses oracle results for unchanged arrays only. No sweep.',
  contact='For current intersecting pairs, project both finite triangles onto face normals, edge-cross axes and in-plane edge normals. Penalize minimum separating translation depth; separated pairs have zero loss. Rebuild active pairs each20steps and release old pairs. All face vertices and current differentiable axes participate. Coplanar shared zero-width axes are ignored; degenerate no-axis cases return0 but cannot bypass actual gate. Subframe contacts map to nearest key for approximate gradient.',
  objective='Original source term +8mean((local_depth/.003)^2)+2max((local_depth/.003)^2); same minimumchange=.01mean(((angles-seedangles)/.2)^2) and smooth=.1mean((second_difference(angles-seedangles)/.05)^2). .003rig-unit normalization is pinned before fitting. No fixed relaxed/opposition/elbow/yaw preference.',
  fixed='Same64keys,17spline controls,4DOFs,rig/skin/camera/source/exclusions,rest body,head,feet. No added hidden-side targets or truth targets for perturbed fit.',
  selection='Only zero crossings in upperarm AND forearm/hand regions at253samples plus no lost fitting hand observations qualify; rank by measured fitting source loss plus minimumchange/smooth. Held-out image and3D errors are evaluation only. Keep raw rejected final.',
  criteria='Correct start unchanged within1e-9rig units and zero crossings. Perturbed contact pass requires zero crossings in both arms/categories, excluded near-hand mean<=2px and no visibility loss. Report prior known3D checks1%diag/5degrees separately; monocular depth remains underdetermined.',
  limitation='Local pair separation may take a wrong depth branch; no global volume/containment or continuous-time guarantee. Sampled full-mesh gate remains authoritative. One static-body control; no default promotion.',
  hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 for name in ['truth.npz','initial.npz','truth-parameters.json','initial-parameters.json','truth-masks.npz','observations.json']:
  shutil.copy2(BASE/name,OUT/name)
 c=control.Control();obs=[o for o in json.loads((OUT/'observations.json').read_text())if o['split']=='fit'];ti=torch.tensor([o['frame']for o in obs]);si=torch.tensor([o['side']for o in obs]);target=torch.tensor([o['uv']for o in obs]);confidence=torch.tensor([1 if o['side']==0 else .6 for o in obs]);oracle=Oracle()
 try:
  for name,seed in [('correct_start','truth'),('perturbed_start','initial')]:
   folder=OUT/name;folder.mkdir();raw=torch.nn.Parameter(torch.tensor(json.loads((OUT/(seed+'-parameters.json')).read_text())['raw']));opt=torch.optim.Adam([raw],lr=.02)
   with torch.no_grad():_,_,a0=c.motion(raw)
   active=set();trace=[];eligible=[]
   for step in range(501):
    opt.zero_grad();G,P,a=c.motion(raw);V=c.m.skin(G,P,c.cf,c.wt);full=c.m.project(c.m.skin(G,P,c.hc,c.hw));delta=a-a0
    if step%20==0:
     with torch.no_grad():
      v=V.numpy();vis,areas=c.raster.centers(v);offset=torch.tensor(np.nan_to_num(vis-full.numpy()));sample=dense(c,G.numpy(),P.numpy())
     path=folder/f'{step:04d}.npz';np.savez_compressed(path,**sample)
     audit=oracle.query(path);dump(folder/f'{step:04d}-audit.json',audit)
     counts=[sum(len(row['sides'][s]['pairs'])for row in audit['rows'])for s in [0,1]]
     active=set()
     for row in audit['rows']:
      key=min(63,int(np.floor(row['frame']/4+.5)))
      for side in row['sides']:
       active.update((key,af,bf)for af,bf in side['pairs'])
     if active:
      contacts=np.array(sorted(active));ct=torch.tensor(contacts[:,0]);af=torch.tensor(c.r.faces[contacts[:,1]]);bf=torch.tensor(c.r.faces[contacts[:,2]])
     actual=float((((torch.tensor(np.nan_to_num(vis))[ti,si]-target)/20).square().mean(-1)*confidence).mean());missing=int(sum(areas[o['frame'],o['side']]==0 for o in obs));reg=.01*(delta/.2).square().mean()+.1*(torch.diff(delta,n=2,dim=0)/.05).square().mean();rank=actual+float(reg.detach())
     feasible=sum(counts)==0 and missing==0
     if feasible:eligible.append(dict(step=step,rank=rank))
     np.savez_compressed(folder/f'{step:04d}-key.npz',R=G.detach().numpy(),position=P.detach().numpy(),raw=raw.detach().numpy())
     trace.append(dict(step=step,crossing_pair_samples=counts,active_pairs=len(active),observed_source=actual,missing_observations=missing,rank=rank,eligible=feasible))
     print(name,trace[-1],flush=True)
    source=((((full+offset)[ti,si]-target)/20).square().mean(-1)*confidence).mean()
    change=.01*(delta/.2).square().mean();smooth=.1*(torch.diff(delta,n=2,dim=0)/.05).square().mean()
    if active:
     # Finite local features; no indefinitely extended facet barriers.
     depth=penetration_depth(V[ct[:,None],af],V[ct[:,None],bf])
     pen=depth/.003;contact=8*pen.square().mean()+2*pen.amax().square()
    else:contact=torch.tensor(0.)
    loss=source+contact+change+smooth;assert torch.isfinite(loss)
    if step==500:break
    loss.backward();opt.step()
   selection=min(eligible,key=lambda z:z['rank'])if eligible else None
   dump(folder/'fit.json',dict(trace=trace,selected=selection,steps=500,final_loss=float(loss.detach())))
   if selection:
    picked=np.load(folder/f"{selection['step']:04d}-key.npz");old=control.OUT;control.OUT=OUT
    try:c.save(name,picked['raw'])
    finally:control.OUT=old
    shutil.copy2(folder/f"{selection['step']:04d}-audit.json",OUT/(name+'-triangle-audit.json'))
   else:print(name,'NO FEASIBLE CHECKPOINT',flush=True)
 finally:
  dump(OUT/'oracle-cache.json',dict(exact_motion_cache_hits=oracle.cache_hits,unique_queries=len(oracle.cache)))
  oracle.close()

if __name__=='__main__':run()
