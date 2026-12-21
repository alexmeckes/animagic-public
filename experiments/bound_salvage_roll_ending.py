"""One deterministic amplitude backoff of the saved ending filter; no refitting."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import skin
from smooth_salvage_roll_ending import temporal,magnitudes,sha
B=ROOT/'experiments/out/salvage_sam_roll';S=ROOT/'experiments/out/salvage_sam_roll_end_cleanup';O=ROOT/'experiments/out/salvage_sam_roll_end_bounded'
O.mkdir(exist_ok=True);assert not (O/'animation.npz').exists()
r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');a=np.load(B/'fall-floor.npz');b=np.load(S/'animation.npz');R=a['R'];P=a['position'];T=len(R)
old=json.loads((S/'metrics.json').read_text());alpha=.99*.03/old['maximum_vertex_change']
protocol=dict(baseline_sha256=sha(B/'fall-floor.npz'),rejected_trial_sha256=sha(S/'animation.npz'),rejected_metrics_sha256=sha(S/'metrics.json'),script_sha256=sha(Path(__file__)),method='One global local-rotation/root correction amplitude, 0.99 * original 0.03 surface limit / observed maximum displacement. No filter rerun, changed thresholds or phase window.',alpha=alpha,gates=json.loads((S/'protocol.json').read_text())['gates'])
(O/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
L=R.copy();M=b['R'].copy()
for j,p in enumerate(r.parents):
 if p>=0:L[:,j]=R[:,p].transpose(0,2,1)@R[:,j];M[:,j]=b['R'][:,p].transpose(0,2,1)@b['R'][:,j]
delta=Rotation.from_matrix((L.transpose(0,1,3,2)@M).reshape(-1,3,3)).as_rotvec()
N=L@Rotation.from_rotvec(delta*alpha).as_matrix().reshape(T,r.n_bones,3,3)
NR=np.empty_like(R);NP=np.empty_like(P)
for j,p in enumerate(r.parents):
 NR[:,j]=N[:,j] if p<0 else NR[:,p]@N[:,j]
 NP[:,j]=P[:,0]+alpha*(b['position'][:,0]-P[:,0]) if p<0 else NP[:,p]+np.einsum('tij,j->ti',NR[:,p],r.heads[j]-r.heads[p])
NR[:97]=R[:97];NP[:97]=P[:97]
V0=skin(r,R,P);V=skin(r,NR,NP);lift=np.maximum(0,-V[:,:,2].min(1));lift[:97]=0;NP[:,:,2]+=lift[:,None];V[:,:,2]+=lift[:,None]
before=temporal(R,P,V0,96);after=temporal(NR,NP,V,96);rot=float(magnitudes(NR@R.transpose(0,1,3,2)).max());v=float(np.linalg.norm(V-V0,axis=-1).max());root=float(np.linalg.norm(NP[:,0]-P[:,0],axis=-1).max())
checks=dict(prefix_exact=np.array_equal(NR[:97],R[:97]) and np.array_equal(NP[:97],P[:97]),angular_acceleration=after['angular_acceleration_rms']<=before['angular_acceleration_rms']*.7,vertex_acceleration=after['vertex_acceleration_rms']<=before['vertex_acceleration_rms']*.7,rotation_bound=rot<=15,vertex_bound=v<=.03,root_bound=root<=.01,floor_clearance=float(V[:,:,2].min())>=-.0001)
foot={}
for label,verts in [('before',V0),('after',V)]:
 foot[label]={}
 for side,ids in [('left',[3,4]),('right',[7,8])]:
  q=verts[120:,r.weights[:,ids].sum(1)>.5];foot[label][side]=dict(max_material_step=float(np.linalg.norm(np.diff(q,axis=0),axis=-1).max()),rms_material_step=float(np.sqrt(np.mean(np.diff(q,axis=0)**2))),minimum_z=float(q[:,:,2].min()))
metrics=dict(before=before,after=after,alpha=alpha,max_rotation_change_deg=rot,max_vertex_change=v,max_root_change=root,extra_floor_lift_max=float(lift.max()),checks=checks,numeric_pass=all(checks.values()),foot_material_motion_last_second=foot)
(O/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');np.savez_compressed(O/'animation.npz',R=NR,position=NP,fps=24.,bone_names=a['bone_names']);print(json.dumps(metrics,indent=2));assert all(checks.values())
