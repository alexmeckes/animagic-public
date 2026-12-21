"""Coupled shoulder skin repair after rejecting independent support cleanup."""
from pathlib import Path
import json,sys,shutil
import numpy as np,torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import dump,sha
OUT=ROOT/'experiments/out/salvage_walk_shoulder_supports';MOTION=ROOT/'experiments/out/salvage_walk_reattach_arms';CHAR=ROOT/'runs/salvage-conditioned-tumble';PROBES=ROOT/'experiments/out/salvage_skintokens_conditioned/probes.npz'

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'weights.npz').exists()
 paths=[Path(__file__),MOTION/'candidate.npz',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',PROBES]
 paths += [ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz',ROOT/'experiments/out/salvage_walk_shoulder_bind/metrics.json',ROOT/'experiments/out/salvage_walk_shoulder_fit/metrics.json']
 dump(OUT/'protocol.json',dict(hypothesis='Rigidly replacing all shoulder supports erases legitimate neck/head weights at collar boundaries. Preserve every original non-leg support, adding nearby arm/trunk supports only to fill four slots; jointly fit neighboring posed edges with displacement preservation.',budget='One650-step CPU float64 Adam fit lr=.035. Six saved walk frames plus37 neutral/single-joint calibration poses; no sweep.',region='Dominant L/R clavicle or upperarm, rest Z .43..67;1392vertices. Measure all incident edges including fixed boundary.',supports='Keep all original non-leg supports including Neck/Head; fill spare slots with same-side Clavicle,Upperarm,Spine02,Forearm. Four normalized positive supports, no leg influences. Coincident vertices share weights.',target='Polar rotation of previous mean edge weights times rest edge vector. Coupled geometry prior; not true skin. Drift penalty .15 scaled .015 rig units.',training='Walking frames0,12,24,36,48,63 and neutral plus independent +/-15degree XYZ rotations of Spine02,L/RClavicle,L/RUpperarm,Waist. All21 saved challenge probes excluded.',fixed='All motion,geometry,materials and outside-region weights; previous crotch patch retained.',evaluation='All64walking frames,excluded21probes,incident edge stretch/compression,per-case regressions,exact preservation,real exported rig surface parity.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 torch.set_num_threads(2);torch.set_default_dtype(torch.float64);r=load_rig(ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz');rest=r.verts_arm;w=r.weights.copy();dom=w.argmax(1);mask=np.isin(dom,[12,13,18,19])&(rest[:,2]>.43)&(rest[:,2]>.0)&(rest[:,2]<.67);ids=np.flatnonzero(mask);_,inv=np.unique(np.round(rest[ids],6),axis=0,return_inverse=True);ng=inv.max()+1;first=np.array([np.flatnonzero(inv==j)[0]for j in range(ng)]);support=[];initial=[]
 for i in ids[first]:
  ss=[int(j)for j in np.flatnonzero(w[i])if j>=9]
  preferred=[12,13,11,14] if rest[i,0]>0 else [18,19,11,20]
  for j in preferred:
   if len(ss)<4 and j not in ss:ss.append(j)
  assert len(ss)==4
  ww=w[i,ss].copy();ww/=ww.sum();support.append(ss);initial.append(ww)

 support=np.array(support)[inv];initial=np.array(initial);raw=torch.nn.Parameter(torch.tensor(np.log(initial+1e-5)));opt=torch.optim.Adam([raw],lr=.035)
 motion=np.load(MOTION/'candidate.npz');Gs=[motion['R'][f]for f in [0,12,24,36,48,63]];Ps=[motion['position'][f]for f in [0,12,24,36,48,63]]
 locals=[np.repeat(np.eye(3)[None],22,0)]
 for j in[11,12,13,18,19,9]:
  for axis in np.eye(3):
   for sign in[-1,1]:
    L=np.repeat(np.eye(3)[None],22,0);L[j]=Rotation.from_rotvec(sign*np.radians(15)*axis).as_matrix();locals.append(L)
 for L in locals:
  G=[];P=[]
  for j,p in enumerate(r.parents):
   if p<0:G.append(L[j]);P.append(r.heads[j])
   else:G.append(G[p]@L[j]);P.append(P[p]+G[p]@(r.heads[j]-r.heads[p]))
  Gs.append(np.stack(G));Ps.append(np.stack(P))
 G=np.stack(Gs);P=np.stack(Ps);basev=np.einsum('tjab,njb->tna',G,w[:,:,None]*(rest[:,None]-r.heads[None]))+np.einsum('nj,tja->tna',w,P)
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=-1);edges,length=edges[length>1e-5],length[length>1e-5];region=mask[edges].any(1);e=edges[region];lens=length[region]
 meanw=(w[e[:,0]]+w[e[:,1]])/2;A=np.einsum('ej,tjab->teab',meanw,G);u,_,vt=np.linalg.svd(A);D=np.tile(np.eye(3),A.shape[:2]+(1,1));D[:,:,-1,-1]=np.linalg.det(u@vt);rot=u@D@vt;target=torch.tensor(np.einsum('teab,eb->tea',rot,rest[e[:,0]]-rest[e[:,1]]));transforms=torch.tensor(np.einsum('tnkab,nkb->tnka',G[:,support],rest[ids,None]-r.heads[support])+P[:,support]);base=torch.tensor(basev);norm=torch.tensor(np.maximum(lens,.002));trace=[]
 for step in range(650):
  opt.zero_grad();weights=torch.softmax(raw,dim=-1)[inv];v=base.clone();v[:,ids]=(transforms*weights[None,:,:,None]).sum(2);vec=v[:,e[:,0]]-v[:,e[:,1]];err=((vec-target)/norm[None,:,None]).square().sum(-1);edge=err.mean()+.15*torch.logsumexp(err.flatten()*5,dim=0)/5;drift=.15*((v[:,ids]-base[:,ids])/.015).square().mean();loss=edge+drift;loss.backward();opt.step()
  if step%100==0:trace.append(dict(step=step,edge=float(edge.detach()),drift=float(drift.detach())));print(step,float(loss.detach()),flush=True)
 W=w.copy();values=torch.softmax(raw,dim=-1).detach().numpy()[inv];W[ids]=0
 for k,i in enumerate(ids):W[i,support[k]]=values[k]
 changed=np.any(abs(W-w)>1e-10,axis=1);assert (np.count_nonzero(W>0,axis=1)<=4).all();assert np.array_equal(W[~mask],w[~mask]);np.savez_compressed(OUT/'weights.npz',weights=W,previous_weights=w,original_weights=np.load(CHAR/'rig/rig_data.npz')['weights'],shoulder_changed=changed,changed=np.any(abs(W-np.load(CHAR/'rig/rig_data.npz')['weights'])>1e-10,axis=1));shutil.copy2(MOTION/'candidate.npz',OUT/'candidate.npz');z=np.load(ROOT/'experiments/out/salvage_walk_crotch_fit/rig_data.npz');payload={k:z[k].copy()for k in z.files};payload['weights']=W;np.savez_compressed(OUT/'rig_data.npz',**payload);dump(OUT/'fit.json',dict(trace=trace,calibration_pose_count=len(G),walk_fit_frames=[0,12,24,36,48,63],support=support.tolist(),vertex_ids=ids.tolist()))
 probe=np.load(PROBES);metrics={};preserve={}
 for label,G,P,names in [('walk',motion['R'],motion['position'],[str(x)for x in range(64)]),('probes',probe['R'],r.heads[None]+probe['t'],probe['names'].tolist())]:
  vv={};stats={}
  for variant,weights in [('baseline',w),('repaired',W)]:
   mesh=np.einsum('tjab,njb->tna',G,weights[:,:,None]*(rest[:,None]-r.heads[None]))+np.einsum('nj,tja->tna',weights,P);vv[variant]=mesh;strain=np.linalg.norm(mesh[:,edges[:,0]]-mesh[:,edges[:,1]],axis=-1)/length;reg=strain[:,region];stats[variant]=dict(max=float(reg.max()),p99=float(np.percentile(reg,99)),min=float(reg.min()),p01=float(np.percentile(reg,1)),full_mesh_edge_max=float(strain.max()),per_pose=[dict(name=str(name),max=float(reg[t].max()),p99=float(np.percentile(reg[t],99)),min=float(reg[t].min()),p01=float(np.percentile(reg[t],1)))for t,name in enumerate(names)])
  delta=vv['repaired']-vv['baseline'];stats['vertex_change']=dict(max=float(np.linalg.norm(delta,axis=-1).max()),changed_rms=float(np.sqrt(np.mean(np.sum(delta[:,changed]**2,axis=-1)))));preserve[label]=float(abs(delta[:,~changed]).max());metrics[label]=stats
 assert all(x==0 for x in preserve.values());dump(OUT/'metrics.json',metrics);dump(OUT/'validation.json',dict(changed_vertices=int(changed.sum()),unchanged_vertices=int((~changed).sum()),max_influences=int(np.count_nonzero(W>0,axis=1).max()),untouched_mesh_error=preserve,motion_sha256=sha(OUT/'candidate.npz'),source_motion_sha256=sha(MOTION/'candidate.npz')))
 print(json.dumps({cohort:{name:{k:v for k,v in ss.items()if k!='per_pose'}for name,ss in stats.items()}for cohort,stats in metrics.items()},indent=2))
if __name__=='__main__':run()
