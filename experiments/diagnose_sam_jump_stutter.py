"""Read-only localization of remaining stutter in the reviewed two-jump case."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.pose_decode import _swing
B=ROOT/'experiments/out';O=B/'salvage_sam_jump_stutter_diagnosis';O.mkdir(exist_ok=True)
source=B/'sam_body4d/human-jump-turn-trajectory-bounded';base=B/'salvage_sam_jump_turn';clean=B/'salvage_sam_jump_opening_cleanup'
a=np.load(clean/'animation.npz');old=np.load(base/'fall-floor.npz');raw=[np.load(f) for f in sorted((source/'output/raw/1').glob('*.npz'))];K=np.stack([z['pred_keypoints_3d'] for z in raw]);names=a['bone_names']
def steps(r):return np.degrees(Rotation.from_matrix((r[1:]@r[:-1].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude()).reshape(len(r)-1,-1)
s=steps(a['R']);periods={}
for name,lo,hi in [('opening',0,40),('first_takeoff',40,64),('first_landing_second_takeoff',64,80),('second_jump',80,101),('ending',101,144)]:
 i,j=np.unravel_index(s[lo:hi].argmax(),s[lo:hi].shape);periods[name]=dict(frame=int(lo+i+1),seconds=(lo+i+1)/24,bone=str(names[j]),max_rotation_step_deg=float(s[lo+i,j]),max_root_step=float(np.linalg.norm(np.diff(a['position'][:,0],axis=0),axis=-1)[lo:hi].max()))
limbs={}
for name,j,c,sk,ek in [('left_forearm',14,15,7,62),('right_forearm',20,21,8,41)]:
 d=K[:,ek]-K[:,sk];d/=np.linalg.norm(d,axis=-1,keepdims=True)
 source_steps=np.degrees(np.arccos(np.clip((d[1:]*d[:-1]).sum(-1),-1,1)))
 p=old['position'];td=p[:,c]-p[:,j];td/=np.linalg.norm(td,axis=-1,keepdims=True)
 target_steps=np.degrees(np.arccos(np.clip((td[1:]*td[:-1]).sum(-1),-1,1)))
 twist=[np.degrees(Rotation.from_matrix(old['R'][t,j]@(_swing(td[t-1],td[t])@old['R'][t-1,j]).T).magnitude()) for t in range(1,len(td))]
 limbs[name]=dict(source_target_direction_step_max_difference_deg=float(abs(source_steps-target_steps).max()),worst_source_direction_step_deg=float(source_steps.max()),worst_source_frame=int(source_steps.argmax()+1),samples={str(t):dict(source_direction_step_deg=float(source_steps[t-1]),raw_target_direction_step_deg=float(target_steps[t-1]),raw_target_twist_step_deg=float(twist[t-1]),cleaned_target_rotation_step_deg=float(s[t-1,j])) for t in [60,61,72,79,80,85,95,98]})
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(user_feedback='There is still a bit of stutter; latest candidate not accepted as finished.',path='Video reconstruction; existing SkinTokens rig; no new GPU or skin changes',periods=periods,limbs=limbs,finding='Large forearm direction jumps already exist in recovered human keypoints. Unsmoothed transfer preserves those direction steps. Twist adds instability but is not their sole source. The bounded opening filter leaves subsequent motion unchanged from sample72.',next_hypothesis='Sequence-level, source-constrained articulated-motion stabilization after GPU recovery and before character transfer; evaluate arms separately from root/contact motion and preserve source takeoff/landing timing. Fixes for second-spin depth remain separate.',unknowns=['Not every large step is an error: action speed, occlusion and motion blur need visual/source constraints','No new repair candidate produced by this diagnostic','Original source is 24FPS; denser playback cannot alone correct erroneous poses'],hashes={str(p.relative_to(ROOT)):sha(p) for p in [clean/'animation.npz',clean/'comparison.mp4',base/'fall-floor.npz',source/'raw-manifest.json',Path(__file__)]})
(O/'diagnosis.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
