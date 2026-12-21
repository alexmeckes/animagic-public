"""Frozen source phase annotations and coupled local paw/ankle ARAP trial."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/raccoon_actionmesh_dense';PREV=ROOT/'experiments/out/raccoon_actionmesh_dense_paws';OUT=ROOT/'experiments/out/raccoon_actionmesh_paw_orientation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,d):(OUT/n).write_text(json.dumps(d,indent=2)+'\n')
def fitrot(a,b):
 u,_,vt=np.linalg.svd(a.T@b);fix=np.eye(3);fix[2,2]=np.linalg.det(vt.T@u.T);return vt.T@fix@u.T

def main():
 assert not (OUT/'candidate.npz').exists();r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');fullx=r.verts_arm;v=np.load(BASE/'candidate.npz')['vertices'];regions=np.load(PREV/'regions.npz');masks=regions['cores'];names=regions['names'].tolist();corr=np.load(BASE/'correspondence.npz');first=corr['unique_first'];inv=corr['original_inverse'];edges=corr['edges'];x=fullx[first];N=len(x);a,b=edges.T;rest=x[a]-x[b];lens=np.linalg.norm(rest,axis=1);height=np.ptp(fullx[:,2]);E=len(edges);G=coo_matrix((np.r_[lens,lens],(np.r_[a,b],np.r_[b,a])),shape=(N,N)).tocsr()
 # Annotated from the frozen source sheets BEFORE fitting; appearance is not calibrated contact.
 flat={
 'front_left': [3,4,5,6,7,8,12,13,14,15,16,17,20,21,22,23,24,25,26,27],
 'front_right':[0,1,2,3,4,8,9,10,11,12,16,17,18,19,20,21,25,26,27,28,29,30],
 'hind_left':[],
 'hind_right':[0,1,2,5,6,7,8,9,10,13,14,15,16,17,18,19,22,23,24,25,26,27,28,29,30]}
 confidence=np.zeros((31,4))
 for k,name in enumerate(names):
  for t in flat[name]:confidence[t,k]=1
  for t in range(1,30):
   if confidence[t,k]==0 and ((t-1 in flat[name]) or (t+1 in flat[name])):confidence[t,k]=.25
 confidence[0]=0
 source_hashes={f'input/{t:04d}.png':sha(ROOT/f'experiments/out/raccoon_actionmesh/input/{t:04d}.png') for t in range(31)}
 save('source-review.json',dict(reviewer='Codex',method='Visual inspection of all31 source crops, color-consistent limb appearances and repeated extension events',mapping={'front_right':'Source near yellow/orange forepaw; extends frames8,16,25','front_left':'Source far blue forepaw; extends frames3,12,20','hind_right':'Source near yellow hind paw','hind_left':'Source far purple hind paw; support uncertain'},important='Image-near is negative-X/right in this recovered registration; plus-X review is not the same physical side as the source. Mapping inferred from phase/color identity, not calibrated camera.',flat_paw_frames=flat,confidence=confidence.tolist(),interpretation='Approximately horizontal visible paw appearance, not measured ground contact. Swing toe-down poses intentionally unconstrained. Far hind has insufficient support evidence and gets no orientation target.',source_hashes=source_hashes,heldout_frames=[6,10,14,23,29],heldout_note='Reserved for visual review of transitions; source appearance was viewed, so these are not independent unseen source observations.'))
 distances=np.array([dijkstra(G,directed=False,indices=np.unique(inv[mask]),min_only=True) for mask in masks]);nearest=np.argmin(distances,axis=0);core=np.zeros(N,bool)
 for mask in masks:core[np.unique(inv[mask])]=True
 # Wider deforming collar; hard outside boundary and core transforms, rest-edge ARAP inside.
 free=(distances.min(0)<.18)&~core;protected=~(free|core);freeidx=np.flatnonzero(free);fixedidx=np.flatnonzero(~free)
 spring=np.maximum(1,np.minimum(1000,(.01/np.maximum(lens,1e-8))**2));B=coo_matrix((np.r_[np.ones(E),-np.ones(E)],(np.r_[np.arange(E),np.arange(E)],np.r_[a,b])),shape=(E,N)).tocsc();L=B.T@diags(spring)@B;lam=.25;A=(L+diags(np.full(N,lam))).tocsc();solver=splu(A[freeidx][:,freeidx].tocsc());cross=A[freeidx][:,fixedidx]
 inputs=[BASE/'candidate.npz',BASE/'correspondence.npz',PREV/'regions.npz',ROOT/'runs/raccoon-fresh/rig/rig_data.npz',ROOT/'runs/raccoon-fresh/rig/rigged.glb',Path(__file__),OUT/'source-review.json']
 save('protocol.json',dict(date='2026-09-16',hypothesis='Source-phase-limited pitch correction with hard rigid paw cores and coupled local ankle ARAP removes erroneous downward pitch without shifting foot centers or moving upper body.',parameters=dict(collar_geodesic_radius=.18,arap_iterations=12,data_weight=lam,short_edge_weights='Same as dense baseline',pitch_correction_fraction=.75,pitch_correction_cap_degrees=35,orientation_axis='World X only; approximate side-view pitch',phase_policy='Frozen source appearance labels with quarter-weight adjacent transitions; no hidden-hind flattening',temporal_smoothing=False,ground_lock=False),gates=dict(orientation_error_reduction_min=.4,old_transition_p95_ratio_max=1.25,new_collar_p95_ratio_max=1.25,core_strain_reduction_min=.9,core_centroid_max_error=1e-6,protected_max_error=1e-10,opening_max_error=1e-6,displacement_max_over_height=.18),hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs},limitations=['Source phase and image-to-rig identity inferred manually; not an automatic phase detector','No calibrated floor or contact-speed objective','No new GPU; saved original-material morph transfer only','One candidate, fixed12 iterations; no parameter sweep']))
 def localrot(y):
  ye=y[a]-y[b];outer=spring[:,None,None]*rest[:,:,None]*ye[:,None,:];cov=np.zeros((N,3,3));np.add.at(cov,a,outer);np.add.at(cov,b,outer);u,_,vt=np.linalg.svd(cov);fix=np.tile(np.eye(3),(N,1,1));fix[:,2,2]=np.linalg.det(vt.transpose(0,2,1)@u.transpose(0,2,1));return vt.transpose(0,2,1)@fix@u.transpose(0,2,1)
 output=[];angles=[];targetangles=[];corrections=[]
 for t,p in enumerate(v):
  y=p[first].copy();base=y.copy();theta=[];pitchlist=[];afterlist=[]
  for k,mask in enumerate(masks):
   center=p[mask].mean(0);origin=fullx[mask].mean(0);R=fitrot(fullx[mask]-origin,p[mask]-center);forward=R@np.array([0.,-1,0]);pitch=np.arctan2(forward[2],-forward[1]);delta=np.clip(.75*pitch*confidence[t,k],-np.radians(35),np.radians(35));R=Rotation.from_rotvec([delta,0,0]).as_matrix()@R;ids=np.unique(inv[mask]);y[ids]=(x[ids]-origin)@R.T+center;theta.append(float(np.degrees(delta)));pitchlist.append(float(np.degrees(pitch)));afterlist.append(float(np.degrees(pitch-delta)))
  fixed=y[fixedidx].copy()
  for iteration in range(12):
   R=localrot(y);desired=np.einsum('eij,ej->ei',.5*(R[a]+R[b]),rest);rhs=B.T@(spring[:,None]*desired)+lam*base;y[freeidx]=solver.solve(rhs[freeidx]-cross@fixed)
  full=y[inv]+(fullx-x[inv]);full[:,0]+=0 # preserve exact protected values after expansion
  full[protected[inv]]=p[protected[inv]]
  # Exact framezero: the baseline rest pose is already feasible; avoid numerical graph drift.
  if t==0:full=p.copy()
  output.append(full);angles.append(pitchlist);targetangles.append(afterlist);corrections.append(theta);print('COUPLED',t+1,'/31',flush=True)
 y=np.array(output);np.savez_compressed(OUT/'candidate.npz',vertices=y,faces=r.faces,fps=8.);np.savez_compressed(OUT/'regions.npz',names=np.array(names),cores=masks,free=free[inv],protected=protected[inv],distances=distances[:,inv],pitch_before=np.array(angles),pitch_target=np.array(targetangles),pitch_corrections=np.array(corrections),confidence=confidence)
 # All comparisons use frozen old masks; also measure the newly touched collar.
 fe=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);fe=fe[np.linalg.norm(fullx[fe[:,0]]-fullx[fe[:,1]],axis=1)>1e-8]
 def strain(seq,es):return abs(np.log(np.maximum(np.linalg.norm(seq[:,es[:,0]]-seq[:,es[:,1]],axis=-1)/np.linalg.norm(fullx[es[:,0]]-fullx[es[:,1]],axis=-1),1e-10)))
 paws={}
 for k,(name,mask) in enumerate(zip(names,masks)):
  oldblend=regions['blends'][k];old=fe[(oldblend[fe]>0).any(1)&~mask[fe].all(1)];collar=(distances[k,inv]<.18);new=fe[collar[fe].any(1)&~mask[fe].all(1)];ce=fe[mask[fe].all(1)];s0=float(np.percentile(strain(v[1:],ce),95));s1=float(np.percentile(strain(y[1:],ce),95));old0=float(np.percentile(strain(v[1:],old),95));old1=float(np.percentile(strain(y[1:],old),95));new0=float(np.percentile(strain(v[1:],new),95));new1=float(np.percentile(strain(y[1:],new),95));c0=v[:,mask].mean(1);c1=y[:,mask].mean(1)
  paws[name]=dict(core_shape_reduction=1-s1/s0,centroid_max_error=float(np.linalg.norm(c1-c0,axis=1).max()),stride_ratio=float(np.ptp(c1[:,1])/np.ptp(c0[:,1])),old_transition_p95_before=old0,old_transition_p95_after=old1,old_transition_ratio=old1/old0,collar_p95_before=new0,collar_p95_after=new1,collar_ratio=new1/new0)
 active=confidence==1;before=np.abs(np.array(angles)[active]);after=np.abs(np.array(targetangles)[active]);reduction=1-float(after.mean()/before.mean());disp=float(np.linalg.norm(y-v,axis=-1).max()/height);opening=float(abs(y[0]-v[0]).max());perr=float(abs(y[:,protected[inv]]-v[:,protected[inv]]).max());gates=dict(orientation=reduction>=.4,old_transitions=all(p['old_transition_ratio']<=1.25 for p in paws.values()),new_collar=all(p['collar_ratio']<=1.25 for p in paws.values()),shape=all(p['core_shape_reduction']>=.9 for p in paws.values()),centroids=all(p['centroid_max_error']<=1e-6 for p in paws.values()),protected=perr<=1e-10,opening=opening<=1e-6,displacement=disp<=.18)
 save('metrics.json',dict(paws=paws,gates=gates,technical_status='passed' if all(gates.values()) else 'failed',orientation_mae_before=float(before.mean()),orientation_mae_after=float(after.mean()),orientation_reduction=reduction,displacement_max_over_height=disp,opening_error=opening,protected_error=perr,protected_vertices=int(protected[inv].sum()),free_vertices=int(free[inv].sum()),floor_min_before=float(v[:,:,2].min()),floor_min_after=float(y[:,:,2].min()),limits='Orientation metric uses the fitted zero-pitch prior, not independent 3D truth. Native31frames only; visual and export review pending.'))
 print((OUT/'metrics.json').read_text())
if __name__=='__main__':main()
