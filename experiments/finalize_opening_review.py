from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.opening_quality import check_exported_opening
from animagic.pipeline import _apply_workflow_summary
from animagic.workflow import record_review
from animagic.workspace import Manifest
from animagic.measurements import digest
RIG=ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'
for name in ['salvage_opening_reference','salvage_opening_torso']:
 out=ROOT/'experiments/out'/name;s=json.loads((out/'result.json').read_text());cdir=Path(s['dir']);qpath=Path(s['quality']['report']);q=json.loads(qpath.read_text())
 check=check_exported_opening(RIG,out/'opening-profile.json',qpath.parent/'glb_subframes.npz',qpath.parent/'glb_opening_reference.json')
 assert check['passed'];q['artifacts']['glb']['checks']['opening_reference_surface']=check;qpath.write_text(json.dumps(q,indent=2)+'\n')
 paths=[out/x for x in ['opening-profile.json','protocol.json','comparison-metrics.json','comparison.mp4','comparison-slow.mp4','other-view.mp4','other-view-slow.mp4','comparison-phases.jpg','other-view-phases.jpg','media-validation.json','pipeline-validation.json']]
 paths += [ROOT/x for x in ['animagic/opening_pose.py','animagic/opening_quality.py','animagic/mocap_pipeline.py','animagic/mocap_config.py','animagic/pipeline.py','tests/test_opening_pose.py','docs/opening-pose.md','docs/reviews/salvage-opening-reference.md']]
 paths += [qpath.parent/'glb_opening_reference.json']
 man=Manifest(cdir/'manifest.json');e=man.data['meta'].get('mocap_evidence',[]);man.meta(mocap_evidence=list(dict.fromkeys(e+[str(x) for x in paths])),opening_development_decision='Opening-only improvement; whole candidate rejected for transition/source/contact and existing fall defects.')
 _apply_workflow_summary(s,cdir,RIG,RIG.parent/'turnaround/cameras.json');(cdir/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
 record_review(cdir,'motion','rejected','Codex agent','Opening reference gate passes; frame15 source error and transition foot penetration worsen vs retained landing baseline. Later motion exactly preserved with its existing head/hand limitations. Reference hold is supplied, not inferred.')
 record_review(cdir,'deformation','rejected','Codex agent','Original conditioned SkinTokens rig unchanged. Actual exported intersections and correspondence checks remain failed; no skin repair or engine qualification.')
 record_review(cdir,'visual','rejected','Codex agent','Sampled source/alternate-camera actual-GLB phase sheets show upright opening, but first-step source mismatch and later hand/head defects remain. Reference arms are outward. Normal/slow videos fully decoded for integrity; no continuous-playback claim.')
 record_review(cdir,'playback','accepted','Codex agent','Scoped one-shot ending check passes; post-frame32 motion exactly preserved. This accepts only the imposed settled ending, not transition quality or engine playback.')
 final=json.loads((cdir/'summary.json').read_text());assert final['status']=='rejected' and not final['export'];(out/'final-result.json').write_text(json.dumps(final,indent=2)+'\n')
 validation=dict(status='opening checks pass; animation rejected',tests='47 targeted tests passed; known Euler singularity warning in synthetic large-angle control',
                 opening_export_check=check,post_release_keys_unchanged=json.loads((out/'comparison-metrics.json').read_text())['later_keys_exact'],
                 hashes={str(x):digest(x) for x in paths},workflow=str(cdir/'workflow.json'))
 (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
 print(name,final['status'],check['samples'],'exported opening samples')
