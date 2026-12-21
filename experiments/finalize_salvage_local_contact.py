"""Validate and bind the local-contact control and its rejected walk regression."""
import json,shutil,py_compile
from pathlib import Path
import numpy as np
import cv2
from experiments.salvage_arm_local_contact import OUT as CONTROL,ROOT,BASE
from experiments.salvage_walk_local_contact import OUT as WALK,BASE as WALK_BASE
from experiments.salvage_goofy_fall import dump,sha

review=ROOT/'docs/reviews/salvage-local-contact.md'
script_names=['salvage_local_triangle_contact','check_salvage_local_triangle_contact','salvage_arm_local_contact','evaluate_salvage_arm_local_contact','check_salvage_arm_local_contact','render_salvage_arm_local_contact','review_salvage_arm_local_contact','salvage_walk_local_contact','evaluate_salvage_walk_local_contact','check_salvage_walk_local_contact','render_salvage_walk_local_contact','review_salvage_walk_local_contact','finalize_salvage_local_contact']
scripts=[ROOT/'experiments'/f'{name}.py'for name in script_names]
for p in scripts:py_compile.compile(str(p),doraise=True)
for p,h in json.loads((CONTROL/'preflight.json').read_text())['hashes'].items():assert sha(Path(p))==h,p
for folder in [CONTROL,WALK]:
 for p,h in json.loads((folder/'protocol.json').read_text())['hashes'].items():assert sha(ROOT/p)==h,p
 media={}
 for path in sorted(folder.glob('*.mp4')):
  cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS);n=0;size=None
  while True:
   ok,frame=cap.read()
   if not ok:break
   n+=1;size=list(frame.shape[:2][::-1])
  cap.release();assert n==64 and fps in [12.8,6.4],(path,n,fps)
  media[path.name]=dict(decoded_frames=n,fps=fps,size=size)
 assert len(media)==(6 if folder==CONTROL else 4)
 dump(folder/'media-validation.json',media)
 render=json.loads((folder/'render-audit.json').read_text())['checks']
 assert len(render)==(4 if folder==CONTROL else 2)
 assert all(len(r['rendered_frames'])==64 and r['joint_max_error']<1e-5 for r in render)
# Check copied evidence instead of attributing fresh renders to the baselines.
for name,old in [('truth','truth'),('old_correct','truth_start_full'),('old_perturbed','perturbed_full')]:
 for view in ['side','orthogonal']:
  for t in range(64):assert sha(CONTROL/f'mesh_frames/{name}_{view}/{t:04d}.png')==sha(BASE/f'mesh_frames/{old}_{view}/{t:04d}.png')
for view in ['side','orthogonal']:
 for t in range(64):assert sha(WALK/f'mesh_frames/baseline_{view}/{t:04d}.png')==sha(WALK_BASE/f'mesh_frames/candidate_{view}/{t:04d}.png')
assert sha(WALK/'baseline.npz')==sha(WALK_BASE/'candidate.npz')
# Match final saved-motion audit against the fitting oracle checkpoint, frame by frame.
for folder,variant,trial,step in [(CONTROL,'correct_start','correct_start',0),(CONTROL,'perturbed_start','perturbed_start',500),(WALK,'rejected','walk',500)]:
 a=json.loads((folder/trial/f'{step:04d}-audit.json').read_text())['rows']
 b=json.loads((folder/'triangle-audit.json').read_text())[variant]['frames']
 assert len(a)==len(b)==253
 for aa,bb in zip(a,b):
  for side in [0,1]:
   assert len(aa['sides'][side]['pairs'])==bb['sides'][side]['all']
   assert aa['sides'][side]['distal']==bb['sides'][side]['forearm_hand']
truth=np.load(CONTROL/'truth.npz');kept=np.load(CONTROL/'correct_start.npz')
assert np.array_equal(truth['R'],kept['R'])and np.array_equal(truth['position'],kept['position'])
cm=json.loads((CONTROL/'metrics.json').read_text())['variants'];ca=json.loads((CONTROL/'triangle-audit.json').read_text())
for name in ['correct_start','perturbed_start']:
 assert all(s['distal_pair_samples']==s['upperarm_pair_samples']==0 for s in ca[name]['summary'].values())
 assert cm[name]['sides']['near']['visible']['heldout']['mean_px']<=2
 assert cm[name]['sides']['near']['visible']['heldout']['missing']==0
 assert max(cm[name]['protected_surface_max_error'].values())==0
 correct=json.loads((CONTROL/name/'fit.json').read_text());assert correct['steps']==500 and len(correct['trace'])==26
fit=json.loads((CONTROL/'perturbed_start/fit.json').read_text());assert fit['selected']['step']==500
assert sum(r['eligible']for r in fit['trace'])==23
wm=json.loads((WALK/'metrics.json').read_text());wf=json.loads((WALK/'fit.json').read_text());wa=json.loads((WALK/'triangle-audit.json').read_text())
assert wf['steps']==500 and len(wf['trace'])==26 and wf['selected']is None
assert not any(r['eligible']for r in wf['trace'])and not(WALK/'candidate.npz').exists()
assert max(wm['preservation'].values())==0
for folder in [CONTROL,WALK]:
 if folder==CONTROL:
  result=dict(status='rejected',export=False,technical_status='contact_control_passed_known_3d_thresholds_failed',diagnostic_task='complete',
   contact_control_status='accepted_for_this_control',correct_start_exact=True,contact_crossing_times=[0,0],eligible_recovery_checkpoints=23,selected_step=500,
   heldout_near_error_px=cm['perturbed_start']['sides']['near']['visible']['heldout']['mean_px'],
   known_3d={s:dict(rotation_mean_deg=m['rotation_mean_deg'],joint_rms_fraction_diagonal=m['joint_rms_fraction_diagonal'],passes_5deg_and_1pct=m['rotation_mean_deg']<=5 and m['joint_rms_fraction_diagonal']<=.01)for s,m in cm['perturbed_start']['sides'].items()},
   interpretation='A contact and image-fidelity control passes. This is not an accepted full3D animation, new rig or generalized solver. The saved walk regression fails.')
 else:
  result=dict(status='rejected',export=False,technical_status='contact_visibility_and_near_fidelity_failed',diagnostic_task='complete',eligible_checkpoints=0,
   raw_final='rejected.npz',crossings=wa['rejected']['summary'],source=wm['variants']['rejected']['source'],common_visible=wm['common_visible'],preservation=wm['preservation'],
   interpretation='No feasible checkpoint. Fewer crossings do not compensate for remaining intersections or lost observations. No baseline replacement.')
 result['visual_review']=dict(reviewer='Codex',date='2026-09-13',scope='Two-view phase sheets inspected; normal/slow MP4s fully decoded. Not live engine playback.',user_acceptance='not_inferred')
 result['scope']=dict(new_gpu_or_fal=False,skin_changes=False,solver_defaults_promoted=False,loop_or_engine_validation=False,collision_limit='Saved arm/body regions at253samples; no solid-volume containment or continuous-time guarantee.')
 dump(folder/'summary.json',result);shutil.copy2(review,folder/'workflow-review.md')
 paths=[p for p in folder.rglob('*')if p.is_file()and p.name!='review-hashes.json']+scripts+[review,ROOT/'docs/animation-workflow.md']
 dump(folder/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p)for p in sorted(paths)})
print('Validated3bounded500-step fits, analytic geometry preflight, contact-control success, rejected walk, independent saved-motion audits, protected surfaces,384new renders,512reused renders and10fully decoded videos.')
