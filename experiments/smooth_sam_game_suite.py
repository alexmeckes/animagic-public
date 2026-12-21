"""One bounded local-pose cleanup; preserve baseline and bake smooth 120fps motion."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import skin,sha
B=ROOT/'experiments/out/salvage_sam_game_suite';O=ROOT/'experiments/out/salvage_sam_game_suite_smooth'

def regularize(values,periodic,pinned):
 n=len(values);D=np.zeros((n if periodic else n-2,n))
 for i in range(len(D)):
  for k,w in enumerate([1,-2,1]):D[i,(i+k)%n]=w
 A=np.eye(n)+1.5*D.T@D;free=np.setdiff1d(np.arange(n),pinned);out=values.copy()
 out[free]=np.linalg.solve(A[np.ix_(free,free)],values[free]-A[np.ix_(free,pinned)]@values[pinned])
 return out

def reconstruct(r,L,root):
 R=np.empty_like(L);P=np.empty((len(L),r.n_bones,3))
 for j,p in enumerate(r.parents):
  R[:,j]=L[:,j] if p<0 else R[:,p]@L[:,j]
  P[:,j]=root if p<0 else P[:,p]+np.einsum('tij,j->ti',R[:,p],r.heads[j]-r.heads[p])
 return R,P

def main():
 O.mkdir(exist_ok=True);r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');H=float(np.ptp(r.verts_arm[:,2]));report={}
 protocol=dict(hypothesis='Small frame-to-frame pose noise plus piecewise-linear 24fps playback contributes to stutter. Test one bounded local quaternion cleanup and smooth interpolation, measuring stages separately.',path='Local post-GPU video reconstruction cleanup; original rig and skin unchanged; no inference.',parameters=dict(second_difference_weight=1.5,local_rotation_caps_degrees=dict(legs=3,trunk=2,arms=5),root_translation_cap_height=.002,dense_fps=120),protected='Original durations/loop phases; one-shot endpoints; jump root keys and rotation keys33–36,49–53 around takeoff/landing. No hold freezing.',stopping_rule='One candidate per action, no sweep. Retain regressions. Joint displacement<=.03H; actual floor deterioration<=.002H; no production acceptance from smoothness alone.',baseline_hashes={a:sha(B/a/'animation.npz') for a in ['walk','run','jump','use']})
 protocol['retained_methods']={'walk':'Interpolation only; first bounded fit rejected for floor regression','jump':'Interpolation only; first bounded fit rejected for hand deviation','run':'Bounded local cleanup plus interpolation','use':'Bounded local cleanup plus interpolation'}
 (O/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 for a in (sys.argv[1:] or ['walk','run','jump','use']):
  z=np.load(B/a/'animation.npz');loop=a in ['walk','run'];R=z['R'][:-1] if loop else z['R'];P=z['position'][:-1] if loop else z['position'];n=len(R);pins=np.array([],int) if loop else np.array([0,n-1]);
  if a=='jump':pins=np.unique(np.r_[pins,33:37,49:54])
  local=np.stack([R[:,j] if p<0 else R[:,p].transpose(0,2,1)@R[:,j] for j,p in enumerate(r.parents)],axis=1);clean=local.copy();root=P[:,0].copy();corrections={}
  for j in range(r.n_bones):
   q=Rotation.from_matrix(local[:,j]).as_quat()
   for i in range(1,n):
    if np.dot(q[i],q[i-1])<0:q[i]*=-1
   v=regularize(q,loop,pins);v/=np.linalg.norm(v,axis=1,keepdims=True);target=Rotation.from_quat(v);base=Rotation.from_quat(q);delta=(base.inv()*target).as_rotvec();angle=np.linalg.norm(delta,axis=1);cap=np.radians(3 if 1<=j<=8 else 5 if j in [12,13,14,15,18,19,20,21] else 2);delta*=np.minimum(1,cap/np.maximum(angle,1e-12))[:,None];clean[:,j]=(base*Rotation.from_rotvec(delta)).as_matrix();corrections[str(r.bone_names[j])]=float(np.degrees(np.linalg.norm(delta,axis=1).max()))
  if a!='jump':root+=np.clip(regularize(root,loop,pins)-root,-.002*H,.002*H)
  if a in ['walk','jump']:
   clean=local.copy();root=P[:,0].copy();corrections={k:0. for k in corrections}
  Rc,Pc=reconstruct(r,clean,root);duration=(len(z['R'])-1)/24;times=np.arange(n+(1 if loop else 0))/24;dense=np.arange(round(duration*120)+1)/120;Ld=np.empty((len(dense),r.n_bones,3,3));Lb=np.empty_like(Ld)
  for j in range(r.n_bones):
   q=Rotation.from_matrix(clean[:,j]).as_quat()
   for i in range(1,n):
    if np.dot(q[i],q[i-1])<0:q[i]*=-1
   if loop:q=np.concatenate([q,q[:1]])
   Ld[:,j]=Rotation.from_quat(CubicSpline(times,q,bc_type='periodic' if loop else 'natural')(dense)).as_matrix()
   native=local[:,j];native=np.concatenate([native,native[:1]]) if loop else native
   Lb[:,j]=Slerp(times,Rotation.from_matrix(native))(dense).as_matrix()
  rp=np.concatenate([root,root[:1]]) if loop else root;rd=CubicSpline(times,rp,bc_type='periodic' if loop else 'natural')(dense);Rnew,Pnew=reconstruct(r,Ld,rd)
  rb=np.concatenate([P[:,0],P[:1,0]]) if loop else P[:,0];rbd=np.stack([np.interp(dense,times,rb[:,k]) for k in range(3)],axis=1);Rbase,Pbase=reconstruct(r,Lb,rbd)
  p=O/a;p.mkdir(exist_ok=True);np.savez_compressed(p/'animation.npz',R=Rnew,position=Pnew,fps=120.,bone_names=r.bone_names);np.savez_compressed(p/'baseline-dense.npz',R=Rbase,position=Pbase,fps=120.,bone_names=r.bone_names)
  np.savez_compressed(p/'cleaned-keys.npz',R=Rc,position=Pc,fps=24.,bone_names=r.bone_names)
  V0=skin(r,Rbase,Pbase);V1=skin(r,Rnew,Pnew)
  def temporal(V):
   acc=np.diff(V,n=2,axis=0)*120**2;jerk=np.diff(V,n=3,axis=0)*120**3
   return dict(acceleration_rms=float(np.sqrt(np.mean(acc**2))),jerk_rms=float(np.sqrt(np.mean(jerk**2))),max_step=float(np.linalg.norm(np.diff(V,axis=0),axis=-1).max()))
  metrics=dict(duration=duration,local_rotation_corrections_deg=corrections,joint_deviation_fraction_height_max=float(np.linalg.norm(Pnew-Pbase,axis=-1).max()/H),surface_deviation_fraction_height_max=float(np.linalg.norm(V1-V0,axis=-1).max()/H),floor_baseline=float(V0[:,:,2].min()),floor_candidate=float(V1[:,:,2].min()),before=temporal(V0),after=temporal(V1),original_key_root_deviation=float(np.abs(Pnew[::5,0]-z['position'][:,0]).max()),limits='Analytic FK/skin at120fps; actual export, collision and visual checks still required. Smoothness does not establish source truth or contact.')
  (p/'cleanup-review.json').write_text(json.dumps(metrics,indent=2)+'\n');report[a]=metrics;print(a,json.dumps({k:v for k,v in metrics.items() if k!='local_rotation_corrections_deg'}),flush=True)
 report={a:json.loads((O/a/'cleanup-review.json').read_text()) for a in ['walk','run','jump','use'] if (O/a/'cleanup-review.json').exists()}
 (O/'cleanup-review.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
