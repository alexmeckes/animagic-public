"""Bound excess front-paw flexion in the frozen original-mesh transfer.

An experimental stylized-motion prior, not measured canine joint limits.
Correct relative rotation before deforming a local collar; no temporal edits.
"""
from pathlib import Path
import sys,json,hashlib,shutil,time
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer'
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_front_paw_bend'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fitrot(a,b):
 a=a-a.mean(0);b=b-b.mean(0);u,_,vt=np.linalg.svd(a.T@b);fix=np.eye(3);fix[2,2]=np.linalg.det(u@vt);return (u@fix@vt).T
def excess(angle):
 # C1-continuous cap: identity to35deg, smooth onset35..55, saturates45.
 if angle<=35:return 0.
 if angle<55:return (angle-35)**2/40
 return angle-45

def main():
 OUT.mkdir(exist_ok=False);(OUT/'dense').mkdir();(OUT/'executed-scripts').mkdir()
 for name in ['original-mesh.npz','original-generated.glb','model-preflight.json','input-provenance.json','landmarks.json']:
  shutil.copy2(BASE/name,OUT/name)
 shutil.copy2(BASE/'workflow-review.json',OUT/'prior-workflow-review.json')
 data=np.load(BASE/'dense/candidate.npz');v=data['vertices'];fullx=np.load(BASE/'original-mesh.npz')['vertices'].astype(float);faces=data['faces'];corr=np.load(BASE/'dense/correspondence.npz');first=corr['unique_first'];inv=corr['original_inverse'];edges=corr['edges'];x=fullx[first];N=len(x);a,b=edges.T;rest=x[a]-x[b];lens=np.linalg.norm(rest,axis=1);E=len(edges);H=np.ptp(x[:,2]);lam=.25;iterations=20
 spring=np.maximum(1,np.minimum(1000,(.01/np.maximum(lens,1e-8))**2));B=coo_matrix((np.r_[np.ones(E),-np.ones(E)],(np.r_[np.arange(E),np.arange(E)],np.r_[a,b])),shape=(E,N)).tocsc();A=(B.T@diags(spring)@B+diags(np.full(N,lam))).tocsc()
 zones=[]
 for name,side in [('front_left',1),('front_right',-1)]:
  zone=(fullx[:,0]*side>.025)&(fullx[:,1]<-.06)
  core=zone&(fullx[:,2]<.045);forearm=zone&(fullx[:,2]>.07)&(fullx[:,2]<.14);affected=zone&(fullx[:,2]<.14)
  coreu=np.unique(inv[core]);free=np.unique(inv[affected&~core]);fixed=np.setdiff1d(np.arange(N),free);assert len(coreu)>10
  zones.append(dict(name=name,core=core,forearm=forearm,affected=affected,coreu=coreu,free=free,fixed=fixed,solver=splu(A[free][:,free].tocsc()),cross=A[free][:,fixed]))
 inputs=[BASE/'dense/candidate.npz',BASE/'dense/correspondence.npz',BASE/'output/deformations_vertices.npy',BASE/'original-mesh.npz',Path(__file__)]
 protocol=dict(created=time.time(),motion_path='novel-motion video reconstruction',hypothesis='Limit excess recovered front-paw rotation relative to its forearm, then solve the ankle transition; preserve paw centers and all unaffected motion.',baseline_user_feedback='the front paw on the mesh bends a bit too much on the end',parameters=dict(core_rest_z_below=.045,forearm_rest_z=[.07,.14],collar_upper_z=.14,side_abs_x_min=.025,front_y_max=-.06,relative_axis='forearm-local X positive flexion',smooth_limit_degrees=dict(unchanged_to=35,transition_ends=55,maximum=45),arap_iterations=iterations,data_weight=lam),gates=dict(center_error_max=1e-8,protected_error_max=1e-10,opening_and_rigid_error_max=1e-6,collar_strain_allowance='baseline p95*1.25+.02 on changed frames',max_displacement_over_height=.08),limits=['Angle bound is an explicit stylized prior, not calibrated veterinary anatomy.','No floor assumption, temporal smoothing, source regeneration, GPU, SkinTokens or rig fitting.','Paw core rigid only when excess bend triggers; no effect on unchanged frames.','One case, one fixed test; collision/contact/generalization remain unqualified.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs})
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 def localrot(y):
  outer=spring[:,None,None]*rest[:,:,None]*(y[a]-y[b])[:,None,:];cov=np.zeros((N,3,3));np.add.at(cov,a,outer);np.add.at(cov,b,outer);u,_,vt=np.linalg.svd(cov);fix=np.tile(np.eye(3),(N,1,1));fix[:,2,2]=np.linalg.det(vt.transpose(0,2,1)@u.transpose(0,2,1));return vt.transpose(0,2,1)@fix@u.transpose(0,2,1)
 def repair(seq):
  output=[];records=[]
  for t,p in enumerate(seq):
   y=p[first].copy();base=y.copy();records_t=[];active=[]
   for z in zones:
    c=z['core'];f=z['forearm'];R=fitrot(fullx[c],p[c]);U=fitrot(fullx[f],p[f]);angle=float(np.degrees(Rotation.from_matrix(U.T@R).as_rotvec()[0]));delta=excess(angle);records_t.append(dict(paw=z['name'],relative_flexion_before=angle,correction_degrees=delta))
    if delta<1e-8:continue
    newR=U@Rotation.from_rotvec(np.radians([-delta,0,0])).as_matrix()@U.T@R;origin=fullx[c].mean(0);center=p[c].mean(0);y[z['coreu']]=(x[z['coreu']]-origin)@newR.T+center;active.append(z)
   if active:
    for iteration in range(iterations):
     R=localrot(y);desired=np.einsum('eij,ej->ei',.5*(R[a]+R[b]),rest);rhs=B.T@(spring[:,None]*desired)+lam*base
     for z in active:y[z['free']]=z['solver'].solve(rhs[z['free']]-z['cross']@y[z['fixed']])
    full=y[inv]+fullx-x[inv];touch=np.any([z['affected'] for z in active],axis=0);full[~touch]=p[~touch]
   else:full=p.copy()
   for z,record in zip(zones,records_t):
    R=fitrot(fullx[z['core']],full[z['core']]);U=fitrot(fullx[z['forearm']],p[z['forearm']]);record['relative_flexion_after_against_frozen_forearm']=float(np.degrees(Rotation.from_matrix(U.T@R).as_rotvec()[0]))
   output.append(full);records.append(records_t)
  return np.array(output),records
 y,records=repair(v)
 # Controls do not use observed sequence targets: rigid transforms and feasible
 # 20-degree distal flexion with an analytic collar must remain untouched.
 controls=[]
 for rot in [[.3,-.2,.1],[-.4,.25,.2]]:
  R=Rotation.from_rotvec(rot).as_matrix();p=fullx@R.T+[.2,-.1,.15];res,_=repair(p[None]);controls.append(float(abs(res[0]-p).max()))
 p=fullx.copy()
 for z in zones:
  pivot=fullx[z['core']].mean(0);Q=Rotation.from_rotvec(np.radians([20,0,0])).as_matrix();blend=z['affected']*np.clip((.07-fullx[:,2])/.025,0,1);p+=blend[:,None]*((fullx-pivot)@Q.T+pivot-fullx)
 res,_=repair(p[None]);feasible=float(abs(res[0]-p).max())
 fe=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),1),axis=0);l=np.linalg.norm(fullx[fe[:,0]]-fullx[fe[:,1]],axis=1);fe=fe[l>1e-8];l=l[l>1e-8]
 def strain(seq,mask):
  ids=mask;return abs(np.log(np.maximum(np.linalg.norm(seq[:,fe[ids,0]]-seq[:,fe[ids,1]],axis=-1)/l[ids],1e-10)))
 paws={}
 for k,z in enumerate(zones):
  c=z['core'];col=z['affected'];active=np.array([r[k]['correction_degrees']>1e-8 for r in records]);coreedges=c[fe].all(1);collaredges=col[fe].any(1)&~coreedges
  before=strain(v,collaredges);after=strain(y,collaredges);cent=np.linalg.norm(y[:,c].mean(1)-v[:,c].mean(1),axis=1)
  paws[z['name']]=dict(changed_frames=np.flatnonzero(active).tolist(),core_centroid_error_max=float(cent.max()),core_strain_p95_before=float(np.percentile(strain(v[active],coreedges),95)) if active.any() else 0,core_strain_p95_after=float(np.percentile(strain(y[active],coreedges),95)) if active.any() else 0,collar_strain_p95_before=float(np.percentile(before[active],95)) if active.any() else 0,collar_strain_p95_after=float(np.percentile(after[active],95)) if active.any() else 0,per_frame_collar_p95_before=np.percentile(before,95,axis=1).tolist(),per_frame_collar_p95_after=np.percentile(after,95,axis=1).tolist())
 protected=~np.any([z['affected'] for z in zones],axis=0);perr=float(abs(y[:,protected]-v[:,protected]).max());disp=np.linalg.norm(y-v,axis=-1);opening=float(abs(y[0]-v[0]).max());gates=dict(centroids=all(p['core_centroid_error_max']<1e-8 for p in paws.values()),protected=perr<1e-10,controls=max(controls+[feasible,opening])<1e-6,collars=all(p['collar_strain_p95_after']<=1.25*p['collar_strain_p95_before']+.02 for p in paws.values()),displacement=disp.max()/H<.08)
 np.savez_compressed(OUT/'dense/candidate.npz',vertices=y,faces=faces,fps=data['fps']);shutil.copy2(BASE/'dense/candidate.npz',OUT/'dense/unconstrained.npz');np.savez_compressed(OUT/'regions.npz',names=np.array([z['name'] for z in zones]),cores=np.array([z['core'] for z in zones]),affected=np.array([z['affected'] for z in zones]),protected=protected)
 report=dict(technical_status='passed' if all(gates.values()) else 'failed',gates={k:bool(v) for k,v in gates.items()},paws=paws,angles=records,opening_error=opening,protected_error=perr,rigid_control_errors=controls,feasible_flexion_control_error=feasible,displacement_max_over_height=float(disp.max()/H),changed_frames=np.flatnonzero(disp.max(1)>1e-8).tolist())
 (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['angles','paws']},indent=2));print(json.dumps(paws,indent=2))
if __name__=='__main__':main()
