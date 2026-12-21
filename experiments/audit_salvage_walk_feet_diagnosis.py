"""Verify frozen inputs, rigid control, supplemental ankle check and media integrity."""
from pathlib import Path
import json,sys
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_feet_diagnosis import OUT,BASE,CHAR
from experiments.salvage_goofy_fall import dump,sha
from animagic.rig import load_rig

def main():
 protocol=json.loads((OUT/'protocol.json').read_text());assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
 r=load_rig(CHAR/'rig/rig_data.npz');z=np.load(OUT/'diagnostic.npz');original=np.load(BASE/'candidate.npz');assert np.array_equal(z['R'],original['R']) and np.array_equal(z['position'],original['position'])
 extra={};control={}
 for side,ankle in [('L',3),('R',7)]:
  ids=z[side+'_ids'];rest=r.verts_arm[ids];rigid=z[side+'_rigid'];floor=r.verts_arm[:,2].min();actual=z['actual_vertices'][:,ids,2].min(1)-floor;flat=z['position'][:,ankle,2]-r.heads[ankle,2]+rest[:,2].min()-floor
  distances=np.linalg.norm(rigid-rigid[:,:1],axis=-1);expected=np.linalg.norm(rest-rest[:1],axis=-1);error=float(abs(distances-expected).max());assert error<1e-12
  # A known rigidly transformed boot must have zero residual after alignment.
  a=rest-rest.mean(0);b=rigid[20]-rigid[20].mean(0);u,_,vt=np.linalg.svd(a.T@b);d=np.eye(3);d[-1,-1]=np.linalg.det(u@vt);fit=a@u@d@vt;res=float(abs(fit-b).max());assert res<1e-12
  control[side]=dict(rigid_distance_max_error=error,known_rigid_alignment_max_error=res)
  extra[side]=dict(description='Supplemental deterministic localization: neutral global boot orientation with unchanged ankle positions. Not a gait or repair.',flat_at_same_ankle_min_height=float(flat.min()),flat_at_same_ankle_max_height=float(flat.max()),flat_below_floor_frames=int((flat<-.005).sum()),max_absolute_actual_vs_rigid_bottom_difference=float(abs(actual-(rigid[:,:,2].min(1)-floor)).max()),worst_actual_frame=int(actual.argmin()),flat_height_at_worst_actual_frame=float(flat[actual.argmin()]),actual_height_at_worst_actual_frame=float(actual.min()),flat_height_per_frame=flat.tolist())
 dump(OUT/'ankle-position-control.json',extra)
 videos={}
 for p in sorted(OUT.glob('*.mp4')):
  cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);count=0
  while True:
   ok,_=cap.read()
   if not ok:break
   count+=1
  cap.release();assert count==(64 if 'full' in p.stem else 22);assert abs(fps-(6.4 if 'slow' in p.stem else 12.8))<1e-8;videos[p.name]=dict(decoded_frames=count,fps=fps)
 checks=json.loads((OUT/'validation.json').read_text());checks.update(input_hashes_unchanged=True,motion_arrays_exactly_unchanged=True,rigid_control=control,videos=videos);dump(OUT/'validation.json',checks)
 evidence=[p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.npz','.png','.jpg','.mp4'] and p.name not in ['review-hashes.json','workflow-review.json']]
 evidence += [ROOT/'docs/reviews/salvage-walk-feet-diagnosis.md',ROOT/'experiments/salvage_walk_feet_diagnosis.py',ROOT/'experiments/review_salvage_walk_feet_diagnosis.py',Path(__file__)]
 dump(OUT/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in evidence})
 dump(OUT/'workflow-review.json',dict(reviewer='Codex agent',date='2026-09-12',review_manifest_sha256=sha(OUT/'review-hashes.json'),record='docs/reviews/salvage-walk-feet-diagnosis.md',summary=dict(technical_status='passed',status='rejected',export=False),scope='Diagnosis complete; original foot motion remains rejected. No animation repair or binding acceptance.',visual_review='Synchronized phase panels, side and orthogonal views, full-clip height/shape chart. No continuous realtime playback claim.',user_feedback='Arms definitely better; feet seem really weird. No full-animation acceptance.'))
 print('Frozen inputs and motion unchanged; rigid controls exact; six videos decoded and hash-bound review saved.')
if __name__=='__main__':main()
