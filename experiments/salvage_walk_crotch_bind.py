"""Local parent-aware, spatially smooth crotch weights on frozen motion and pose probes."""
from pathlib import Path
import json,sys,shutil
import numpy as np
from scipy.sparse import coo_matrix,diags
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import dump,sha
OUT=ROOT/'experiments/out/salvage_walk_crotch_bind';MOTION=ROOT/'experiments/out/salvage_walk_far_foot';CHAR=ROOT/'runs/salvage-conditioned-tumble';PROBES=ROOT/'experiments/out/salvage_skintokens_conditioned/probes.npz'

def run():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'weights.npz').exists(),'Preserve completed bind trial'
 paths=[Path(__file__),MOTION/'candidate.npz',CHAR/'rig/rig_data.npz',CHAR/'rig/rigged.glb',PROBES]
 dump(OUT/'protocol.json',dict(hypothesis='Neighboring crotch vertices have discontinuous calf/thigh supports. Move calf influence to its parent thigh in the central pelvis and smooth neighboring weights with tapered boundaries.',path='Local deformation repair after frozen far-foot motion. No motion fitting, new SkinTokens or remote GPU.',budget='One deterministic patch; 20 adjacency averaging steps at .6 mixing with .4 parent-reassigned weights; no pose-loss fitting or parameter sweep.',region='abs(X)<.075, Z=.17..37 in rest armature coordinates. Smoothstep fades to full influence at absX<=.015, Z>=.205 and Z<=.30. All outside weights unchanged.',seams='Group coincident rest positions rounded to 1e-6 for shared adjacency and identical patch weights.',supports='Calf2->thigh1, calf6->thigh5 inside target; smooth and restrict target to Hip/L_Thigh/R_Thigh/Waist before blending original weights. First implementation aborted before producing a candidate because diffusion introduced tiny distant-bone influences; fixed target-support projection, no quality-based sweep. If a transition row exceeds four influences, merge its smallest calf into its parent. Never renormalize untouched rows.',evaluation='Frozen 64-frame walk plus all 21 saved independent articulation probes, which are development regressions, not new unseen truth. Compare all edges incident to changed vertices, including boundaries; max/p99 stretching and min/p1 compression, each probe, movement from original bind, unaffected mesh and feet.',limitations='Strain improvement does not prove anatomical surface truth. No whole-rig qualification. Original input topology and materials retained.',hashes={str(p.relative_to(ROOT)):sha(p)for p in paths}))
 r=load_rig(CHAR/'rig/rig_data.npz');v=r.verts_arm;w=r.weights.copy();faces=r.faces
 def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
 alpha=(1-smooth((abs(v[:,0])-.015)/.06))*smooth((v[:,2]-.17)/.035)*(1-smooth((v[:,2]-.30)/.07));active=alpha>1e-12
 _,inverse=np.unique(np.round(v,6),axis=0,return_inverse=True);n=inverse.max()+1;count=np.bincount(inverse);groupw=np.zeros((n,22));np.add.at(groupw,inverse,w);groupw/=count[:,None];target=groupw.copy();target[:,1]+=target[:,2];target[:,2]=0;target[:,5]+=target[:,6];target[:,6]=0
 edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0);ge=inverse[edges];ge=ge[ge[:,0]!=ge[:,1]];adj=coo_matrix((np.ones(len(ge)*2),(np.r_[ge[:,0],ge[:,1]],np.r_[ge[:,1],ge[:,0]])),shape=(n,n)).tocsr();adj.data[:]=1;degree=np.asarray(adj.sum(1)).ravel();adj=diags(1/np.maximum(1,degree))@adj
 smoothed=target.copy()
 for _ in range(20):smoothed=.4*target+.6*(adj@smoothed)
 smoothed[:,[j for j in range(22) if j not in [0,1,5,9]]]=0;smoothed/=np.maximum(smoothed.sum(1,keepdims=True),1e-12)
 candidate=w.copy();candidate[active]=(1-alpha[active,None])*w[active]+alpha[active,None]*smoothed[inverse[active]];merged=0
 for i in np.flatnonzero(active):
  while np.count_nonzero(candidate[i]>1e-10)>4:
   choices=[j for j in [2,6]if candidate[i,j]>1e-10];assert choices,'Unexpected supports';j=min(choices,key=lambda j:candidate[i,j]);candidate[i,{2:1,6:5}[j]]+=candidate[i,j];candidate[i,j]=0;merged+=1
  candidate[i,candidate[i]<1e-10]=0;candidate[i]/=candidate[i].sum()
 # Enforce identical values for touched seam groups, then verify the four-weight cap.
 for g in np.unique(inverse[active]):
  ids=np.flatnonzero((inverse==g)&active);candidate[ids]=candidate[ids].mean(0)
 assert (np.count_nonzero(candidate>1e-10,axis=1)<=4).all();assert np.array_equal(candidate[~active],w[~active]);assert np.allclose(candidate.sum(1),1,atol=2e-7)
 changed=np.any(abs(candidate-w)>1e-10,axis=1);np.savez_compressed(OUT/'weights.npz',weights=candidate,original_weights=w,changed=changed,alpha=alpha);shutil.copy2(MOTION/'candidate.npz',OUT/'candidate.npz');raw=np.load(CHAR/'rig/rig_data.npz');payload={k:raw[k].copy()for k in raw.files};payload['weights']=candidate;np.savez_compressed(OUT/'rig_data.npz',**payload)
 length=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=-1);edges,length=edges[length>1e-5],length[length>1e-5];region=changed[edges].any(1);probe=np.load(PROBES);motion=np.load(MOTION/'candidate.npz');metrics={};preserve={};meshes={}
 for label,G,P,names in [('walk',motion['R'],motion['position'],[str(x)for x in range(64)]),('probes',probe['R'],r.heads[None]+probe['t'],probe['names'].tolist())]:
  meshes[label]={};stats={}
  for variant,W in [('baseline',w),('repaired',candidate)]:
   mesh=np.einsum('tjab,njb->tna',G,W[:,:,None]*(v[:,None]-r.heads[None]))+np.einsum('nj,tja->tna',W,P);meshes[label][variant]=mesh;strain=np.linalg.norm(mesh[:,edges[:,0]]-mesh[:,edges[:,1]],axis=-1)/length;reg=strain[:,region];stats[variant]=dict(max=float(reg.max()),p99=float(np.percentile(reg,99)),min=float(reg.min()),p01=float(np.percentile(reg,1)),full_mesh_edge_max=float(strain.max()),per_pose=[dict(name=str(name),max=float(reg[t].max()),p99=float(np.percentile(reg[t],99)),min=float(reg[t].min()),p01=float(np.percentile(reg[t],1)))for t,name in enumerate(names)])
  delta=meshes[label]['repaired']-meshes[label]['baseline'];stats['vertex_change']=dict(max=float(np.linalg.norm(delta,axis=-1).max()),changed_rms=float(np.sqrt(np.mean(np.sum(delta[:,changed]**2,axis=-1)))));preserve[label]=float(abs(delta[:,~changed]).max());metrics[label]=stats
 assert all(x==0 for x in preserve.values());dump(OUT/'metrics.json',metrics);dump(OUT/'validation.json',dict(changed_vertices=int(changed.sum()),unchanged_vertices=int((~changed).sum()),boundary_support_merges=merged,max_influences=int(np.count_nonzero(candidate>1e-10,axis=1).max()),untouched_mesh_error=preserve,motion_sha256=sha(OUT/'candidate.npz'),source_motion_sha256=sha(MOTION/'candidate.npz')))
 print(json.dumps({label:{k:v for k,v in rows.items()if k=='vertex_change' or k in ['baseline','repaired']} for label,rows in metrics.items()},indent=2))
if __name__=='__main__':run()
