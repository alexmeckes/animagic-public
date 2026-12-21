"""Coupled paw/elbow surface fit with a hard displacement budget.

The prior short-collar candidate is immutable. This fit extends through the elbow,
uses topology-connected four-hop neighborhoods, and enforces the prior8%-height
paw displacement budget when selecting the rotation target.
"""
from pathlib import Path
import sys,json,hashlib,shutil,time
import numpy as np
from scipy.sparse import diags,coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.shape_preserving_surface import ShapeFit
from experiments.repair_hurdle_front_paw_bend import fitrot,excess
BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer'
PRIOR=ROOT/'experiments/out/dog_actionmesh_hurdle_front_paw_bend'
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_coupled_front_leg_seams'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False);(OUT/'dense').mkdir();(OUT/'executed-scripts').mkdir()
 for name in ['original-mesh.npz','original-generated.glb','model-preflight.json','input-provenance.json','landmarks.json']:shutil.copy2(BASE/name,OUT/name)
 shutil.copy2(PRIOR/'workflow-review.json',OUT/'prior-rejected-review.json')
 data=np.load(BASE/'dense/candidate.npz');v=data['vertices'];fullx=np.load(BASE/'original-mesh.npz')['vertices'].astype(float);faces=data['faces'];corr=np.load(BASE/'dense/correspondence.npz');first=corr['unique_first'];inv=corr['original_inverse'];x=fullx[first];f=inv[faces];N=len(x);H=np.ptp(fullx[:,2]);budget=.08*H;iterations=60;lam=.03
 inputs=[BASE/'dense/candidate.npz',BASE/'dense/correspondence.npz',BASE/'original-mesh.npz',PRIOR/'candidate.npz' if (PRIOR/'candidate.npz').exists() else PRIOR/'dense/candidate.npz',Path(__file__),ROOT/'experiments/shape_preserving_surface.py']
 protocol=dict(created=time.time(),motion_path='novel-motion video reconstruction',hypothesis='Allow a topology-connected lower-leg/elbow collar to share the paw correction; bound the paw target displacement before solving instead of squeezing all change below the wrist.',changes_from_rejected=dict(collar_upper_rest_z=[.14,.245],neighborhood_hops=[1,4],data_weight=[.25,lam],iterations=[20,iterations],rotation_target='Same smooth relative-angle policy, limited by exact maximum core displacement <=8%height'),frozen='Original transfer, torso, back limbs, tail, unaffected frames and paw centers',parameters=dict(core_z_below=.045,forearm_reference_z=[.07,.14],collar_z_below=.245,front_y_below=-.06,side_abs_x_min=.025,hops=4,data_weight=lam,iterations=iterations,rotation_budget_max_displacement_over_height=.08),gates=dict(center_error_max=1e-8,protected_error_max=1e-10,opening_error_max=1e-6,max_displacement_over_height=.08,old_collar_p95_allowance='baseline*1.25+.02; compare same frozen region',new_collar_p95_allowance='baseline*1.25+.02'),limits=['Experimental surface fit, not an anatomical bone rig or veterinary angle constraint.','Hard motion budget can prevent reaching45degrees; report achieved angles.','No contact, collision or engine qualification; no GPU or SkinTokens.','No temporal smoothing; local changes may introduce continuity issues and require review.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs})
 protocol['structural_fix']='Restore all original seam/inverse-length springs alongside four-hop topology; enforce8% per-vertex trust region for the free collar. Prior topology-only fit failed seam strain; no threshold relaxation.'
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 print('GRAPH',flush=True);sf=ShapeFit(x,f,hops=4,data_weight=lam,iterations=iterations)
 # Preserve the original inverse-length springs and virtual UV-seam links.
 # Extended topology neighborhoods supplement them; they do not replace them.
 seam=corr['edges'];length=np.linalg.norm(x[seam[:,0]]-x[seam[:,1]],axis=1)
 sf.a=np.r_[sf.a,seam[:,0]];sf.b=np.r_[sf.b,seam[:,1]];sf.edges=np.column_stack([sf.a,sf.b]);sf.d=x[sf.a]-x[sf.b];sf.w=np.r_[sf.w,np.maximum(1,np.minimum(1000,(.01/np.maximum(length,1e-8))**2))];E=len(sf.a)
 sf.B=coo_matrix((np.r_[np.ones(E),-np.ones(E)],(np.r_[np.arange(E),np.arange(E)],np.r_[sf.a,sf.b])),shape=(E,N)).tocsc();sf.incidence=abs(sf.B).T.tocsr()
 A=(sf.B.T@diags(sf.w)@sf.B+diags(np.full(N,lam))).tocsc();zones=[]
 for name,side in [('front_left',1),('front_right',-1)]:
  zone=(fullx[:,0]*side>.025)&(fullx[:,1]<-.06);core=zone&(fullx[:,2]<.045);fore=zone&(fullx[:,2]>.07)&(fullx[:,2]<.14);affected=zone&(fullx[:,2]<.245);coreu=np.unique(inv[core]);free=np.unique(inv[affected&~core]);fixed=np.setdiff1d(np.arange(N),free)
  zones.append(dict(name=name,core=core,fore=fore,old=zone&(fullx[:,2]<.14),affected=affected,coreu=coreu,free=free,fixed=fixed,solver=splu(A[free][:,free].tocsc()),cross=A[free][:,fixed]))
 def repair(p):
  y=p[first].copy();base=y.copy();active=[];records=[]
  for z in zones:
   c=z['core'];R=fitrot(fullx[c],p[c]);U=fitrot(fullx[z['fore']],p[z['fore']]);angle=float(np.degrees(Rotation.from_matrix(U.T@R).as_rotvec()[0]));requested=excess(angle);delta=requested;origin=fullx[c].mean(0);center=p[c].mean(0)
   def core_at(deg):
    rr=U@Rotation.from_rotvec(np.radians([-deg,0,0])).as_matrix()@U.T@R
    return (fullx[c]-origin)@rr.T+center,rr
   if delta>1e-8:
    if np.linalg.norm(core_at(delta)[0]-p[c],axis=1).max()>budget:
     lo,hi=0.,delta
     for _ in range(48):
      mid=(lo+hi)/2
      if np.linalg.norm(core_at(mid)[0]-p[c],axis=1).max()>budget*(1-1e-8):hi=mid
      else:lo=mid
     delta=lo
    _,newR=core_at(delta);y[z['coreu']]=(x[z['coreu']]-origin)@newR.T+center;active.append(z)
   records.append(dict(paw=z['name'],relative_before=angle,requested_correction=requested,applied_correction=delta))
  if not active:return p.copy(),records
  history=[]
  for iteration in range(iterations):
   rr=sf.rotations(y);desired=np.einsum('eij,ej->ei',.5*(rr[sf.a]+rr[sf.b]),sf.d);rhs=sf.B.T@(sf.w[:,None]*desired)+lam*base;old=y.copy()
   for z in active:
    proposal=z['solver'].solve(rhs[z['free']]-z['cross']@y[z['fixed']]);delta=proposal-base[z['free']];norm=np.linalg.norm(delta,axis=1);fraction=np.minimum(1,budget*(1-1e-8)/np.maximum(norm,1e-12));y[z['free']]=base[z['free']]+delta*fraction[:,None]
   step=float(np.linalg.norm(y-old,axis=1).max()/H);history.append(step)
   if step<1e-6:break
  full=y[inv]+fullx-x[inv];touch=np.any([z['affected'] for z in active],axis=0);full[~touch]=p[~touch]
  for z,rec in zip(zones,records):
   R=fitrot(fullx[z['core']],full[z['core']]);U=fitrot(fullx[z['fore']],full[z['fore']]);oldU=fitrot(fullx[z['fore']],p[z['fore']]);rec.update(relative_after=float(np.degrees(Rotation.from_matrix(U.T@R).as_rotvec()[0])),relative_after_frozen_forearm=float(np.degrees(Rotation.from_matrix(oldU.T@R).as_rotvec()[0])),iterations=len(history),last_step_over_height=history[-1])
  return full,records
 output=[];angles=[]
 for t,p in enumerate(v):
  y,records=repair(p);output.append(y);angles.append(records);print('COUPLED',t,records,flush=True)
 y=np.array(output);np.savez_compressed(OUT/'dense/candidate.npz',vertices=y,faces=faces,fps=data['fps']);shutil.copy2(BASE/'dense/candidate.npz',OUT/'dense/unconstrained.npz');np.savez_compressed(OUT/'regions.npz',names=np.array([z['name'] for z in zones]),cores=np.array([z['core'] for z in zones]),affected=np.array([z['affected'] for z in zones]))
 # Nontrivial equivariance control on a changed landing pose; same local policy
 # must commute with a world rigid transform, not depend on world-up.
 Q=Rotation.from_rotvec([.31,-.22,.18]).as_matrix();shift=np.array([.2,-.1,.15]);control,_=repair(v[20]@Q.T+shift);equivariance=float(abs(control-(y[20]@Q.T+shift)).max());rigid,_=repair(fullx@Q.T+shift);rigid_error=float(abs(rigid-(fullx@Q.T+shift)).max())
 fe=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),1),axis=0);length=np.linalg.norm(fullx[fe[:,0]]-fullx[fe[:,1]],axis=1);fe=fe[length>1e-8];length=length[length>1e-8]
 def strain(seq,mask):return abs(np.log(np.maximum(np.linalg.norm(seq[:,fe[mask,0]]-seq[:,fe[mask,1]],axis=-1)/length[mask],1e-10)))
 paws={}
 for k,z in enumerate(zones):
  active=np.array([rs[k]['applied_correction']>1e-8 for rs in angles]);core=z['core'];result=dict(changed_frames=np.flatnonzero(active).tolist(),centroid_error_max=float(np.linalg.norm(y[:,core].mean(1)-v[:,core].mean(1),axis=1).max()))
  for name,region in [('old',z['old']),('new',z['affected'])]:
   e=region[fe].any(1)&~core[fe].all(1);b0=strain(v,e);b1=strain(y,e);result[name]=dict(before=float(np.percentile(b0[active],95)),after=float(np.percentile(b1[active],95)),per_frame_before=np.percentile(b0,95,axis=1).tolist(),per_frame_after=np.percentile(b1,95,axis=1).tolist())
  paws[z['name']]=result
 protected=~np.any([z['affected'] for z in zones],axis=0);perr=float(abs(y[:,protected]-v[:,protected]).max());disp=np.linalg.norm(y-v,axis=-1);opening=float(abs(y[0]-v[0]).max());gates=dict(centroids=all(d['centroid_error_max']<1e-8 for d in paws.values()),protected=perr<1e-10,controls=max(equivariance,rigid_error,opening)<1e-6,old_collar=all(d['old']['after']<=d['old']['before']*1.25+.02 for d in paws.values()),new_collar=all(d['new']['after']<=d['new']['before']*1.25+.02 for d in paws.values()),displacement=disp.max()/H<=.08)
 report=dict(technical_status='passed' if all(gates.values()) else 'failed',gates={k:bool(v) for k,v in gates.items()},paws=paws,angles=angles,controls=dict(equivariance_error=equivariance,rigid_error=rigid_error),opening_error=opening,protected_error=perr,displacement_max_over_height=float(disp.max()/H),changed_frames=np.flatnonzero(disp.max(1)>1e-8).tolist(),graph_edges=len(sf.edges))
 (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['paws','angles']},indent=2))
 for name in ['repair_hurdle_coupled_front_leg_seams.py','shape_preserving_surface.py']:shutil.copy2(ROOT/'experiments'/name,OUT/'executed-scripts'/name)
 script=(BASE/'executed-scripts/render_dog_jump_dense.py').read_text().replace('dog_actionmesh_hurdle_shape_transfer','dog_actionmesh_hurdle_coupled_front_leg_seams');(OUT/'executed-scripts/render_dog_jump_dense.py').write_text(script)
if __name__=='__main__':main()
