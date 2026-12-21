"""One bounded opening/first-takeoff cleanup; second jump and ending frozen."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import convolve1d
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import skin,sha
from smooth_salvage_roll_ending import magnitudes
B=ROOT/'experiments/out/salvage_sam_jump_turn';O=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup'
def metrics(r,p,v,lo,hi):
 vel=Rotation.from_matrix((r[1:]@r[:-1].transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec().reshape(len(r)-1,-1,3)
 return dict(rotation_step_max_deg=float(np.degrees(np.linalg.norm(vel[lo:hi],axis=-1)).max()),angular_acceleration_rms=float(np.sqrt(np.mean(np.diff(vel,axis=0)[lo:hi-1]**2))),surface_acceleration_rms=float(np.sqrt(np.mean(np.diff(v,n=2,axis=0)[lo:hi-1]**2))),root_step_max=float(np.linalg.norm(np.diff(p[:,0],axis=0)[lo:hi],axis=-1).max()))
def main():
 O.mkdir(exist_ok=True);assert not (O/'animation.npz').exists()
 rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');z=np.load(B/'fall-floor.npz');R=z['R'];P=z['position'];T=len(R)
 protocol=dict(baseline_animation_sha256=sha(B/'fall-floor.npz'),baseline_preview_sha256=sha(B/'comparison.mp4'),baseline_blend_sha256=sha(B/'salvage-jump-turn.blend'),script_sha256=sha(Path(__file__)),hypothesis='Short temporal filtering reduces idle jitter and one-frame arm reversal before first takeoff while preserving both jumps and later timing.',method='Five-sample Gaussian sigma 1 on local SO(3) log charts and root; strength .7 through frame 64, quintic fade to zero by 72.',budget='One fixed filter candidate; no GPU, new inference, rigging or skin edits.',gates=dict(idle_acceleration_reduction=.3,takeoff_acceleration_reduction=.3,max_rotation_change_deg=45,max_surface_change=.15,max_root_change=.015,max_extra_floor_lift=.005),scope='Source reviewed idle and first takeoff; late first flight fades out. Samples 72 onward exactly unchanged. Human display is separately recolored without motion changes.',limits='Per-case reviewed interval. Prior second-spin depth failure and between-frame landing penetration remain. No general default promotion.')
 (O/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 L=R.copy()
 for j,p in enumerate(rig.parents):
  if p>=0:L[:,j]=R[:,p].transpose(0,2,1)@R[:,j]
 # Chart confined to opening and beginning of first turn; excludes the later spin.
 ref=L[32];rv=Rotation.from_matrix((ref.transpose(0,2,1)[None]@L[:75]).reshape(-1,3,3)).as_rotvec().reshape(75,rig.n_bones,3)
 kernel=np.exp(-.5*np.arange(-2,3,dtype=float)**2);kernel/=kernel.sum();M=ref[None]@Rotation.from_rotvec(convolve1d(rv,kernel,axis=0,mode='nearest').reshape(-1,3)).as_matrix().reshape(75,rig.n_bones,3,3)
 w=np.clip((np.arange(75)-64)/8,0,1);w=.7*(1-w**3*(10-15*w+6*w**2));delta=Rotation.from_matrix((L[:75].transpose(0,1,3,2)@M).reshape(-1,3,3)).as_rotvec().reshape(75,rig.n_bones,3)
 N=L.copy();N[:75]=L[:75]@Rotation.from_rotvec((delta*w[:,None,None]).reshape(-1,3)).as_matrix().reshape(75,rig.n_bones,3,3)
 root=P[:,0].copy();root[:75]+=(convolve1d(root[:75],kernel,axis=0,mode='nearest')-root[:75])*w[:,None]
 NR=np.empty_like(R);NP=np.empty_like(P)
 for j,p in enumerate(rig.parents):
  NR[:,j]=N[:,j] if p<0 else NR[:,p]@N[:,j]
  NP[:,j]=root if p<0 else NP[:,p]+np.einsum('tij,j->ti',NR[:,p],rig.heads[j]-rig.heads[p])
 NR[72:]=R[72:];NP[72:]=P[72:];V0=skin(rig,R,P);V=skin(rig,NR,NP);lift=np.maximum(0,-V[:,:,2].min(1));lift[72:]=0;NP[:,:,2]+=lift[:,None];V[:,:,2]+=lift[:,None]
 before={n:metrics(R,P,V0,a,b) for n,a,b in [('idle',0,40),('takeoff',40,64),('transition',64,73)]};after={n:metrics(NR,NP,V,a,b) for n,a,b in [('idle',0,40),('takeoff',40,64),('transition',64,73)]}
 rotation_change=float(magnitudes(NR@R.transpose(0,1,3,2)).max());surface_change=float(np.linalg.norm(V-V0,axis=-1).max());root_change=float(np.linalg.norm(NP[:,0]-P[:,0],axis=-1).max())
 checks=dict(later_motion_exact=np.array_equal(NR[72:],R[72:]) and np.array_equal(NP[72:],P[72:]),idle_improved=after['idle']['angular_acceleration_rms']<=.7*before['idle']['angular_acceleration_rms'],takeoff_improved=after['takeoff']['angular_acceleration_rms']<=.7*before['takeoff']['angular_acceleration_rms'],rotation_bound=rotation_change<=45,surface_bound=surface_change<=.15,root_bound=root_change<=.015,extra_lift_bound=float(lift.max())<=.005,integer_floor=float(V[:,:,2].min())>=-.0001)
 report=dict(before=before,after=after,max_rotation_change_deg=rotation_change,max_surface_change=surface_change,max_root_change=root_change,extra_floor_lift_max=float(lift.max()),checks=checks,numeric_pass=all(checks.values()))
 np.savez_compressed(O/'animation.npz',R=NR,position=NP,fps=24.,bone_names=z['bone_names']);(O/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert all(checks.values()),'Retain failed trial; no silent weight sweep.'
if __name__=='__main__':main()
