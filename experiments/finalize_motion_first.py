from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/motion_first_diagnostic'
media=json.loads((OUT/'media-validation.json').read_text());audit=json.loads((OUT/'render-audit.json').read_text())
assert len(media)==12 and len(audit['checks'])==6
assert all(c['blender_joint_max_error']<1e-5 for c in audit['checks'])
paths=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.npz','.bvh','.mp4','.json','.jpg'] and not p.name in ['review.json']]
paths += [ROOT/p for p in ['docs/motion-first-direction.md','docs/reviews/motion-first-diagnostic.md','experiments/motion_first_diagnostic.py','experiments/render_motion_first.py','experiments/review_motion_first.py','animagic/reference_motion.py']]
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
report=dict(date='2026-09-13',reviewer='Codex agent',direction='User approved motion-first diagnostic architecture; no animation approval inferred.',
 decisions={'fall_motion':'rejected on proxy as well as target','known_run_transfer':'direction and bone-length transfer verified; contact adaptation unqualified',
 'target_skin':'unqualified; run also exposes deformation','independent_human_inference':'not implemented or tested in this diagnostic','engine_or_export':'not qualified'},
 visual_evidence='Sampled two-camera run/opening/fall phase images; full normal/slow media decode checks. Camera framing corrected; motion unchanged.',
 services='Cached motion only; CPU direction transfer and Blender review. No new GPU inference or SkinTokens.',
 next_step='Evaluate independent human-motion recovery on the same short fall source; acquire a matched known3Dfall control. Keep target skin frozen until motion is credible.',
 validation={'media_files':len(media),'rendered_pose_checks':sum(c['frames'] for c in audit['checks']),'bone_head_tolerance':1e-5,'transfer_report':str(OUT/'transfer-metrics.json')},hashes=hashes)
(OUT/'review.json').write_text(json.dumps(report,indent=2)+'\n')
print('Saved direction and diagnostic review:',len(hashes),'artifacts;',report['validation'])
