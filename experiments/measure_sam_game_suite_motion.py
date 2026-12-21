"""Report whole-clip temporal motion diagnostics without smoothing or pass tuning."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'experiments/out/salvage_sam_game_suite'
for action in ['walk','run','jump','use']:
 p=O/action
 if not (p/'full-action.npz').exists():continue
 reports={}
 for file in ['full-action.npz','animation.npz']:
  z=np.load(p/file);R=z['R'];P=z['position'];names=[str(s) for s in z['bone_names']];fps=float(z['fps'])
  rel=R[1:]@R[:-1].swapaxes(-1,-2);angles=np.degrees(np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1)));fi,bi=np.unravel_index(angles.argmax(),angles.shape)
  step=np.linalg.norm(np.diff(P,axis=0),axis=-1);acc=np.linalg.norm(np.diff(P,n=2,axis=0),axis=-1)*fps**2
  reports[file]=dict(frames=len(R),fps=fps,rotation_step_max_degrees=float(angles.max()),rotation_step_p95_degrees=float(np.percentile(angles,95)),largest_rotation_step=dict(destination_frame=int(fi+1),bone=names[bi]),joint_step_max=float(step.max()),joint_acceleration_p95=float(np.percentile(acc,95)),joint_acceleration_max=float(acc.max()))
 report=dict(action=action,motion=reports,limits='Diagnostics only: fast intentional motion and reconstruction jitter are not separated by derivative magnitudes. No temporal quality pass inferred from these numbers.')
 (p/'temporal-review.json').write_text(json.dumps(report,indent=2)+'\n')
 print(action,reports['full-action.npz']['largest_rotation_step'],reports['full-action.npz']['rotation_step_max_degrees'])
