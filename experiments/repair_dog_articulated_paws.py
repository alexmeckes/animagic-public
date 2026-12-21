"""Bounded distal support test, frozen motion, jump/trot and independent probes."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from experiments.repair_dog_skintokens_paw_binding import evaluate,fk
BASE=ROOT/'experiments/out/dog_actionmesh_jump';OUT=BASE/'articulated_paws';OLD=ROOT/'experiments/out/dog_actionmesh/skintokens/paw_binding'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):(OUT/n).write_text(json.dumps(d,indent=2)+'\n')
def main():
 OUT.mkdir(exist_ok=False);r=load_rig(BASE/'skeletal/rig_data.npz');x=r.verts_world;H=np.ptp(x[:,2]);w=r.weights.astype(float);new=w.copy();regions=np.load(OLD/'regions.npz');policy=json.loads((OLD/'protocol.json').read_text());chains={n:[r.bone_names.index(j) for j in c] for n,c in policy['chains'].items()};affected={}
 for name,side in [('front_left',1),('front_right',-1)]:
  chain=chains[name];wrist=chain[-2];zone=(x[:,0]*side>.025)&(x[:,1]<-.06);pivot=float(r.heads[wrist,2]);upper=float((r.heads[chain[-3],2]+pivot)/2);u=np.clip((upper-x[:,2])/(upper-pivot),0,1);alpha=zone*u*u*(3-2*u);take=alpha>0;local=w[take].copy();local[:,:]=0;local[:,wrist]=1;mass=local.sum(1)
  local/=mass[:,None];new[take]=(1-alpha[take,None])*w[take]+alpha[take,None]*local;affected[name]=int(take.sum())
 touched=np.max(abs(new-w),axis=1)>1e-8;new[~touched]=w[~touched];data=dict(np.load(BASE/'skeletal/rig_data.npz'));data['weights']=new.astype(np.float32);np.savez_compressed(OUT/'rig_data.npz',**data);new=data['weights'].astype(float);assert (new>0).sum(1).max()<=5
 save('protocol.json',dict(date='2026-09-16',hypothesis='Pivot-aligned rigid distal paw avoids the above-joint boundary strain seen in firm_paws; blend between wrist and mid-forearm. Keep the generated skeleton, rest mesh and all non-front weights.',policy=dict(full_correction_below='Actual wrist head height per limb',unchanged_above='Midpoint of wrist and forearm heads',distal_support='Single existing wrist bone; smooth blend above wrist pivot to mid-forearm; may add that wrist influence at collar' ,changed_vertices=int(touched.sum())),frozen='All joint rotations/root motion, mesh/rest geometry, skeleton, texture, dense target; unchanged back paws',checks=dict(front_paw_strain_reduction_min=.30,paw_center_regression_over_height_max=.005,surface_p95_regression_over_height_max=.002,collar_probe_strain_allowance='baseline*1.10+.02',pose_fit_stage='Require paw rigidity and independent collar probes first; retain frozen-motion path changes, then fit once with declared joint limits',protected_vertices_tolerance=1e-6),limits=['Binding test on jump, prior trot and independent extreme poses; no GPU','Known X bilateral,-Y forward,Z up dog anatomy; not arbitrary-animal policy','Previous jump motion/flight rejection stays active'],hashes={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'skeletal/rig_data.npz',BASE/'skeletal/fit/motion.npz',BASE/'skeletal/fit/evaluated.npz',OLD/'refit/motion.npz',OLD/'refit/evaluated.npz',Path(__file__)]}))
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=1);edges=edges[length>1e-7];length=length[length>1e-7]
 def strain(v,ids):
  use=np.isin(edges,ids).all(1);z=np.linalg.norm(v[:,edges[use,0]]-v[:,edges[use,1]],axis=-1)/length[use];return float(np.percentile(abs(np.log(np.maximum(z,1e-8))),95))
 reports={}
 for label,folder in [('jump',BASE/'skeletal/fit'),('trot',OLD/'refit')]:
  m=np.load(folder/'motion.npz');geo=np.load(folder/'evaluated.npz');a=geo['vertices'];b=evaluate(r,new,m['R'],m['position']);truth=geo['target'];paws={}
  for name in chains:
   ids=regions[name];ca=a[:,ids].mean(1);cb=b[:,ids].mean(1);ct=truth[:,ids].mean(1);paws[name]=dict(baseline_strain=strain(a,ids),candidate_strain=strain(b,ids),baseline_center_error=float(np.percentile(np.linalg.norm(ca-ct,axis=-1)/H,95)),candidate_center_error=float(np.percentile(np.linalg.norm(cb-ct,axis=-1)/H,95)),center_shift_p95=float(np.percentile(np.linalg.norm(ca-cb,axis=-1)/H,95)))
  reports[label]=dict(paws=paws,baseline_surface_p95=float(np.percentile(np.linalg.norm(a-truth,axis=-1)[1:]/H,95)),candidate_surface_p95=float(np.percentile(np.linalg.norm(b-truth,axis=-1)[1:]/H,95)),protected_max_displacement=float(abs(a[:,~touched]-b[:,~touched]).max()))
  np.savez_compressed(OUT/f'{label}-evaluated.npz',vertices=b,target=truth,faces=r.faces,fps=float(m['fps']),index=geo['index'])
 q=[np.zeros((len(r.parents),3))];labels=['neutral']
 for name,chain in chains.items():
  for j in [chain[0],chain[-2]]:
   for axis in range(3):
    for deg in [-30,30]:
     v=np.zeros((len(r.parents),3));v[j,axis]=np.deg2rad(deg);q.append(v);labels.append(f'{name}/{r.bone_names[j]}/{axis}/{deg}')
 for name in ['front_left','front_right']:
  for j,angle in [(chains[name][-2],90),(chains[name][-3],60)]:
   for axis in range(3):
    for deg in [-angle,angle]:
     v=np.zeros((len(r.parents),3));v[j,axis]=np.deg2rad(deg);q.append(v);labels.append(f'{name}/{r.bone_names[j]}/{axis}/{deg}')
 R,P=fk(r,np.array(q));a=evaluate(r,w,R,P);b=evaluate(r,new,R,P);pr={}
 for name in ['front_left','front_right']:
  # Transition includes the edited .025-.06 band and adjacent forearm.
  side=1 if name.endswith('left') else -1;ids=np.flatnonzero((x[:,0]*side>.025)&(x[:,1]<-.06)&(x[:,2]>=.06)&(x[:,2]<.125));pr[name]=dict(baseline=strain(a,ids),candidate=strain(b,ids))
 np.savez_compressed(OUT/'probes.npz',baseline=a,candidate=b,R=R,position=P,names=np.array(labels))
 gates=dict(jump_shape=all(reports['jump']['paws'][n]['candidate_strain']<=.7*reports['jump']['paws'][n]['baseline_strain'] for n in ['front_left','front_right']),trajectory=all(z['candidate_center_error']<=z['baseline_center_error']+.005 for d in reports.values() for z in d['paws'].values()),surface=all(d['candidate_surface_p95']<=d['baseline_surface_p95']+.002 for d in reports.values()),probes=all(z['candidate']<=z['baseline']*1.1+.02 for z in pr.values()),protected=all(d['protected_max_displacement']<1e-6 for d in reports.values()))
 save('metrics.json',dict(status='passed' if all(gates.values()) else 'failed',gates=gates,cases=reports,probe_count=len(q),probe_transition=pr));print((OUT/'metrics.json').read_text())
if __name__=='__main__':main()
