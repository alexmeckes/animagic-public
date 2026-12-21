"""Bind exact preserved/rejected outputs and the review after validation."""
import json,py_compile,shutil
import numpy as np
from experiments.salvage_arm_triangle_repair import OUT,ROOT,BASE
from experiments.salvage_goofy_fall import dump,sha

protocol=json.loads((OUT/'protocol.json').read_text())
for p,h in protocol['hashes'].items():assert sha(ROOT/p)==h,p
for name in ['truth.npz','initial.npz','observations.json','truth-masks.npz']:
 assert sha(OUT/name)==sha(BASE/name),name
correct=json.loads((OUT/'correct_start/fit.json').read_text());bad=json.loads((OUT/'perturbed_start/fit.json').read_text())
assert correct['steps']==bad['steps']==500
assert len(correct['trace'])==len(bad['trace'])==26
assert all(row['eligible'] for row in correct['trace'])
assert not any(row['eligible'] for row in bad['trace'])
assert bad['selected'] is None and not(OUT/'perturbed_start.npz').exists()
assert correct['selected']==dict(step=0,rank=0.0)
truth=dict(np.load(OUT/'truth.npz'));kept=dict(np.load(OUT/'correct_start.npz'))
assert np.array_equal(truth['R'],kept['R']) and np.array_equal(truth['position'],kept['position'])
checks=json.loads((OUT/'subframe-validation.json').read_text())
assert all(max(v['protected_surface_error'].values())==0 and v['bone_length_max_error']<1e-10 for v in checks.values())
audit=json.loads((OUT/'triangle-audit.json').read_text())
for side in audit['correct_start']['summary'].values():assert side['distal_pair_samples']==side['upperarm_pair_samples']==0
for name,trial,step in [('correct_start','correct_start',0),('perturbed_rejected','perturbed_start',500)]:
 oracle=json.loads((OUT/trial/f'{step:04d}-audit.json').read_text())['rows']
 final=audit[name]['frames'];assert len(oracle)==len(final)==253
 for a,b in zip(oracle,final):
  for side in [0,1]:
   assert len(a['sides'][side]['pairs'])==b['sides'][side]['all']
   assert a['sides'][side]['distal']==b['sides'][side]['forearm_hand']
render=json.loads((OUT/'render-audit.json').read_text())
assert len(render['checks'])==4 and all(len(x['rendered_frames'])==64 and x['joint_max_error']<1e-5 for x in render['checks'])
for name,old in [('truth','truth'),('old_correct','truth_start_full'),('old_perturbed','perturbed_full')]:
 for view in ['side','orthogonal']:
  for t in range(64):assert sha(OUT/f'mesh_frames/{name}_{view}/{t:04d}.png')==sha(BASE/f'mesh_frames/{old}_{view}/{t:04d}.png')
media=json.loads((OUT/'media-validation.json').read_text());assert len(media)==6
assert all(v['decoded_frames']==64 and v['fps'] in [12.8,6.4] for v in media.values())
files=['salvage_arm_triangle_repair.py','salvage_arm_triangle_oracle.py','evaluate_salvage_arm_triangle_repair.py','check_salvage_arm_triangle_repair.py','diagnose_salvage_arm_triangle_planes.py','render_salvage_arm_triangle_repair.py','review_salvage_arm_triangle_repair.py','finalize_salvage_arm_triangle_repair.py']
scripts=[ROOT/'experiments'/p for p in files]
for p in scripts:py_compile.compile(str(p),doraise=True)
dump(OUT/'summary.json',dict(status='rejected',export=False,technical_status='preservation_passed_recovery_failed',diagnostic_task='complete',
    correct_start=dict(exactly_preserved=True,eligible_checkpoints=26,selected_step=0,crossing_times=0),
    perturbed_start=dict(eligible_checkpoints=0,selected_step=None,raw_final='perturbed_rejected.npz',near_distal_crossing_times=253,far_distal_crossing_times=126),
    preservation=dict(samples=253,head_and_boot_surface_error=0),
    validation=dict(new_rendered_frames=256,reused_baseline_frames=384,fully_decoded_videos=6,oracle_matches_separate_saved_motion_audit=True),
    visual_review=dict(reviewer='Codex',date='2026-09-13',decision='Recovery rejected; preservation control accepted only for this case.',scope='Two-view phase sheets and a late recovery frame, normal/slow videos fully decoded. No live engine playback or user acceptance inferred.'),
    next='Test corrections based on local finite intersecting features and release inactive contacts; verify feasible-pose compatibility before fitting.',
    saved_walk='Unchanged; no rerun because recovery control failed.',
    limits=['Local CPU only; saved SkinTokens rig and crotch patch reused.','One static-body control, not walking or detector/generalization evidence.','Far hand has no observations.','Sampled arm/body triangle crossings, not continuous collision or containment proof.','No accepted animation export, loop or engine validation; no defaults promoted.']))
review=ROOT/'docs/reviews/salvage-arm-triangle-repair.md';shutil.copy2(review,OUT/'workflow-review.md')
paths=[p for p in OUT.rglob('*')if p.is_file()and p.name!='review-hashes.json']+scripts+[review,ROOT/'docs/animation-workflow.md']
dump(OUT/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p)for p in sorted(paths)})
print('Verified input hashes, immutable controls, two500-step fits, hard-gate decisions, separate253-sample audit,256new renders,384copied renders and6fully decoded videos.')
