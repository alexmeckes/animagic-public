"""Bounded forearm-twist continuity on the current, unrejected Salvage motion."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from animagic.rotation_continuity import stabilize_axial_roll
from transfer_sam_salvage import skin,sha
B=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup';O=ROOT/'experiments/out/salvage_sam_jump_twist_continuity'
def main():
 O.mkdir(exist_ok=True);assert not (O/'animation.npz').exists()
 protocol=dict(hypothesis='Bounded smoothing of transported axial roll reduces forearm twist snaps while preserving every current joint position.',baseline_sha256=sha(B/'animation.npz'),baseline_preview_sha256=sha(B/'comparison.mp4'),script_sha256=sha(Path(__file__)),implementation_sha256=sha(ROOT/'animagic/rotation_continuity.py'),parameters=dict(strength=4,max_change_deg=30,body_frame_bone=11,bones=[14,20],leaf_hands_follow=True),gates=dict(joint_position_max_error=1e-10,twist_acceleration_reduction=.3,max_rotation_change_deg=30,max_surface_displacement=.06,max_world_step_regression_deg=2,integer_floor=-.0001),scope='Existing SkinTokens rig. Current opening-cleanup baseline, not rejected arm fit. No GPU inference, root or arm-direction changes. One candidate, no parameter sweep.',limits='Unobserved axial roll is a continuity prior; no claim of anatomical twist truth. Existing directional jumps and depth failure remain.')
 (O/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 z=np.load(B/'animation.npz');R=z['R'];P=z['position'];N=R.copy();rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');arms={}
 for bone,child in [(14,15),(20,21)]:
  N[:,bone],rep=stabilize_axial_roll(R[:,bone],R[:,11],rig.heads[child]-rig.heads[bone])
  N[:,child]=N[:,bone]@R[:,bone].transpose(0,2,1)@R[:,child]
  before=float(np.sqrt(np.mean(np.diff(rep['raw_twist_radians'],n=2)**2)));after=float(np.sqrt(np.mean(np.diff(rep['smoothed_twist_radians'],n=2)**2)))
  arms[str(rig.bone_names[bone])]=dict(before_twist_acceleration_rms=before,after_twist_acceleration_rms=after,max_correction_deg=float(abs(rep['correction_degrees']).max()),**{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in rep.items()})
 # FK independently verifies that changed bone orientations still encode the same positions.
 fk=np.empty_like(P)
 for j,parent in enumerate(rig.parents):fk[:,j]=P[:,j] if parent<0 else fk[:,parent]+np.einsum('tij,j->ti',N[:,parent],rig.heads[j]-rig.heads[parent])
 error=float(abs(fk-P).max());V=skin(rig,N,P);oldV=skin(rig,R,P);surface=float(np.linalg.norm(V-oldV,axis=-1).max())
 rotation=float(np.degrees(Rotation.from_matrix((N@R.transpose(0,1,3,2)).reshape(-1,3,3)).magnitude()).max())
 def steps(m):return np.degrees(Rotation.from_matrix((m[1:]@m[:-1].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude()).reshape(len(m)-1,-1)
 before=steps(R[:,[14,20]]);after=steps(N[:,[14,20]])
 fixed=[i for i in range(rig.n_bones) if i not in [14,15,20,21]]
 checks=dict(joints_fixed=error<=1e-10,other_rotations_fixed=np.array_equal(N[:,fixed],R[:,fixed]),twist_improved=all(a['after_twist_acceleration_rms']<=.7*a['before_twist_acceleration_rms'] for a in arms.values()),rotation_bound=rotation<=30+1e-8,surface_bound=surface<=.06,max_world_step=after.max()<=before.max()+2,integer_floor=float(V[:,:,2].min())>=-.0001)
 checks={k:bool(v) for k,v in checks.items()}
 report=dict(arms=arms,fk_joint_position_max_error=error,max_surface_displacement=surface,max_rotation_change_deg=rotation,before_max_forearm_step_deg=float(before.max()),after_max_forearm_step_deg=float(after.max()),integer_floor_min=float(V[:,:,2].min()),checks=checks,numeric_pass=all(checks.values()))
 np.savez_compressed(O/'animation.npz',R=N,position=P,fps=z['fps'],bone_names=z['bone_names']);(O/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({**{k:v for k,v in report.items() if k!='arms'},'arms':{k:{x:y for x,y in v.items() if not isinstance(y,list)} for k,v in arms.items()}},indent=2))
if __name__=='__main__':main()
