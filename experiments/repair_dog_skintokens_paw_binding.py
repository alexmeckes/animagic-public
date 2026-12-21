"""Remove anatomically unrelated limb influences; freeze rig geometry and motion."""
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/dog_actionmesh/skintokens';OUT=BASE/'paw_binding';OUT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def evaluate(r,w,R,P):
 y=np.zeros((len(R),len(w),3))
 for j in range(len(r.parents)):y+=w[None,:,j,None]*(np.einsum('fij,vj->fvi',R[:,j],r.verts_arm-r.heads[j])+P[:,j,None,:])
 return y@r.arm_world[:3,:3].T+r.arm_world[:3,3]
def fk(r,local):
 L=Rotation.from_rotvec(local.reshape(-1,3)).as_matrix().reshape(*local.shape[:2],3,3);R=np.zeros_like(L);P=np.zeros_like(local)
 for j,p in enumerate(r.parents):
  if p<0:R[:,j]=L[:,j];P[:,j]=r.heads[j]
  else:R[:,j]=R[:,p]@L[:,j];P[:,j]=P[:,p]+np.einsum('fij,j->fi',R[:,p],r.heads[j]-r.heads[p])
 return R,P

def main():
 assert not (OUT/'rig_data.npz').exists(),'Preserve completed candidate'
 r=load_rig(BASE/'rig_data.npz');m=np.load(BASE/'fit/motion.npz');original=np.load(BASE/'fit/evaluated.npz');target=original['target'];x=r.verts_world;H=float(np.ptp(x[:,2]));W=r.weights.astype(float);chains={};regions={};collars={};allowed={};tapers={}
 leaves=[j for j in range(len(r.parents)) if not np.any(r.parents==j) and r.heads[j,2]<.065]
 assert len(leaves)==4,'Expected four distinct low limb endpoints'
 for leaf in leaves:
  side='left' if r.heads[leaf,0]>0 else 'right';limb='front' if r.heads[leaf,1]<0 else 'hind';name=f'{limb}_{side}';assert name not in chains
  chain=[];j=leaf
  while j>=0 and abs(r.heads[j,0])>.02:chain.append(j);j=int(r.parents[j])
  chain.reverse();chains[name]=chain;anc=[]
  while j>=0:anc.append(j);j=int(r.parents[j])
  allowed[name]=chain+anc;sgn=1 if side=='left' else -1;ysign=-1 if limb=='front' else 1
  zone=(x[:,0]*sgn>.025)&(x[:,1]*ysign>.06);regions[name]=zone&(x[:,2]<.06);collars[name]=zone&(x[:,2]>=.06)&(x[:,2]<.15)
  u=np.clip((.15-x[:,2])/.07,0,1);tapers[name]=zone*u*u*(3-2*u)
 protocol=dict(date='2026-09-16',hypothesis='Unrelated hind-foot weights on the front paw cause nonlocal pulling and crumpling; removing those influences should improve paw shape with exactly frozen joint motion.',diagnostic='Right-front paw averages about 5.5% bone_30 hind-toe influence, with 12 vertices dominated by that bone; local paw rotations are not extreme.',policy='For each distal limb keep only its own inferred branch and trunk ancestors, renormalize remaining existing weights; full correction below Z=.08, smooth taper to zero at Z=.15. No added influences, geometry edit or bone/motion edit.',anatomy='Quadruped with known X bilateral / -Y forward / Z up convention. Four low terminal branches inferred from generated skeleton; not a universal arbitrary-animal rule.',chains={n:[r.bone_names[j] for j in c] for n,c in chains.items()},allowed={n:[r.bone_names[j] for j in c] for n,c in allowed.items()},gates=dict(affected_paw_strain_reduction_min=.30,unrelated_paw_probe_response_reduction_min=.90,global_strain_ratio_max=1.02,paw_trajectory_regression_over_height_max=.005,ankle_probe_strain_allowance='baseline*1.10 + .02',protected_vertices_exact=True),probes='Neutral plus each limb root and paw joint independently rotated +/-30 degrees about each of three rest axes. Not derived from the trot or used for fitting.',hashes={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'rig_data.npz',BASE/'fit/motion.npz',BASE/'fit/evaluated.npz',Path(__file__)]})
 save('protocol.json',protocol);np.savez_compressed(OUT/'regions.npz',**{n:np.flatnonzero(v) for n,v in regions.items()},**{n+'_collar':np.flatnonzero(v) for n,v in collars.items()})
 repaired=W.copy();contamination={}
 for name,ids in allowed.items():
  take=tapers[name]>0;local=W[take].copy();wrong=np.ones(W.shape[1],bool);wrong[ids]=False;local[:,wrong]=0;mass=local.sum(1);assert np.all(mass>1e-6),'No valid local weights; needs separate repair policy'
  local/=mass[:,None];f=tapers[name][take,None];repaired[take]=W[take]*(1-f)+local*f
  contamination[name]=dict(mean_wrong_weight=float(W[regions[name]][:,wrong].sum(1).mean()),max_wrong_weight=float(W[regions[name]][:,wrong].sum(1).max()),paw_vertices=int(regions[name].sum()))
 repaired/=repaired.sum(1,keepdims=True)
 # Keep untouched rows byte-identical; no global renormalization changes.
 touched=np.any(repaired!=W,axis=1)&(np.max(np.stack(list(tapers.values())),axis=0)>0);repaired[~touched]=W[~touched]
 assert (repaired>0).sum(1).max()<=4 and np.isfinite(repaired).all()
 data=dict(np.load(BASE/'rig_data.npz'));data['weights']=repaired.astype(np.float32);np.savez_compressed(OUT/'rig_data.npz',**data);repaired=data['weights'].astype(float)
 y=evaluate(r,repaired,m['R'],m['position']);baseline=original['vertices'];assert np.max(abs(y[:,~touched]-baseline[:,~touched]))<1e-6
 local=[np.zeros((len(r.parents),3))];labels=['neutral'];probe_owner=[None]
 for name,chain in chains.items():
  for j in [chain[0],chain[-2]]:
   for axis in range(3):
    for sign in [-1,1]:
     q=np.zeros((len(r.parents),3));q[j,axis]=np.deg2rad(30)*sign;local.append(q);labels.append(f'{name}/{r.bone_names[j]}/{axis}/{sign}');probe_owner.append(name)
 R,P=fk(r,np.array(local));p0=evaluate(r,W,R,P);p1=evaluate(r,repaired,R,P)
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=1);edges=edges[length>1e-7];length=length[length>1e-7]
 def strain(v,region=None):
  use=np.ones(len(edges),bool) if region is None else region[edges].all(1)
  z=np.linalg.norm(v[:,edges[use,0]]-v[:,edges[use,1]],axis=-1)/length[use];return float(np.percentile(abs(np.log(np.maximum(z,1e-8))),95))
 pawreport={}
 for name,mask in regions.items():
  a=target[:,mask].mean(1);b=baseline[:,mask].mean(1);c=y[:,mask].mean(1);other=[i for i,owner in enumerate(probe_owner) if owner and owner!=name]
  response0=float(np.linalg.norm(p0[other][:,mask]-x[mask],axis=-1).max());response1=float(np.linalg.norm(p1[other][:,mask]-x[mask],axis=-1).max())
  pawreport[name]=dict(baseline_strain=strain(baseline,mask),candidate_strain=strain(y,mask),baseline_center_p95_over_height=float(np.percentile(np.linalg.norm(a-b,axis=1)/H,95)),candidate_center_p95_over_height=float(np.percentile(np.linalg.norm(a-c,axis=1)/H,95)),stride_ratio=float(np.ptp(c[:,1])/np.ptp(a[:,1])),unrelated_probe_response_baseline=response0,unrelated_probe_response_candidate=response1,collar_probe_strain_baseline=strain(p0,collars[name]),collar_probe_strain_candidate=strain(p1,collars[name]))
 affected=pawreport['front_right'];global0=strain(baseline);global1=strain(y);gates=dict(affected_paw_strain=affected['candidate_strain']<=affected['baseline_strain']*.7,unrelated_probe_response=affected['unrelated_probe_response_candidate']<=affected['unrelated_probe_response_baseline']*.1,global_strain=global1<=global0*1.02,trajectory=all(p['candidate_center_p95_over_height']<=p['baseline_center_p95_over_height']+.005 for p in pawreport.values()),stride=all(.85<=p['stride_ratio']<=1.15 for p in pawreport.values()),collar_probes=all(p['collar_probe_strain_candidate']<=p['collar_probe_strain_baseline']*1.1+.02 for p in pawreport.values()))
 err=np.linalg.norm(y-target,axis=-1)/H;whole=dict(surface_p95_over_height=float(np.percentile(err[1:],95)),surface_pass=bool(np.percentile(err[1:],95)<=.03),paw_center_pass=all(p['candidate_center_p95_over_height']<=.03 for p in pawreport.values()))
 report=dict(technical_status='passed' if all(gates.values()) else 'failed',gates={n:bool(v) for n,v in gates.items()},contamination=contamination,paws=pawreport,changed_vertices=int(touched.sum()),protected_vertices=int((~touched).sum()),protected_max_displacement=float(abs(y[:,~touched]-baseline[:,~touched]).max()),global_strain_baseline=global0,global_strain_candidate=global1,whole_asset_original_gates=whole,probe_count=len(local),skeleton_and_motion='exactly unchanged',limits='Static anatomical filtering tested on one dog; no new skin learning, motion optimization, contact, engine or independent action qualification.')
 save('metrics.json',report);np.savez_compressed(OUT/'evaluated.npz',vertices=y,target=target,faces=r.faces,fps=8,index=original['index']);np.savez_compressed(OUT/'probes.npz',baseline=p0,candidate=p1,R=R,position=P,names=np.array(labels));shutil.copyfile(BASE/'fit/motion.npz',OUT/'motion.npz');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
