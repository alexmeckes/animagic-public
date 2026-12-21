"""One assisted jump fit, after explicit proposal review; preserves manual gaps."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.video_observations import admit_observations
from animagic.workflow import digest

OUT=ROOT/'experiments/out/salvage_observation_preparation'
proposals=OUT/'proposals.json';evaluation=json.loads((OUT/'evaluation.json').read_text())
# Reviewed on admission-review.jpg at native-source frames10,20,28,44,51.
# Nose44 sits on the changing profile edge; keep the previous manual observation.
accepted=[f"{r['point']}:{r['frame']}" for r in evaluation['rows']
          if r['split']=='fit' and 'error_px' in r and (r['frame'],r['point'])!=(44,'nose')]
decisions={'proposals_sha256':digest(proposals),'reviewer':'Codex agent / 2026-09-13',
 'reason':'Inspected admission-review.jpg source overlays at frames10,20,28,44,51. These points remain on the intended approximate visible surface within the existing32px uncertainty. This is 2D source-proxy review, not measured joint identity/depth or animation acceptance.',
 'accepted_ids':accepted,'rejected_ids':['nose:44'],
 'rejection_reason':'Turning nose silhouette no longer follows the same surface proxy reliably.',
 'visual_evidence':{'path':str(OUT/'admission-review.jpg'),'sha256':digest(OUT/'admission-review.jpg')},
 'phase_decision':'Do not use silhouette phase proposals: takeoff/landing disagree with reviewed source timing. Preserve original recipe phases.'}
with (OUT/'decisions.json').open('x') as f:json.dump(decisions,f,indent=2);f.write('\n')
admit_observations(proposals,OUT/'decisions.json',OUT/'admitted.json')
base=ROOT/'experiments/out/salvage_jump/annotations.json';manual=json.loads(base.read_text())
admitted=json.loads((OUT/'admitted.json').read_text());replacement={(r['frame'],r['point']):r for r in admitted['labels']}
labels=[replacement.get((r['frame'],r['point']),r) for r in manual['labels']]
assert len(labels)==len(manual['labels']) and sum(r['split']=='heldout' for r in labels)==22
assert [r for r in labels if r['split']=='heldout']==[r for r in manual['labels'] if r['split']=='heldout']
merged={'labels':labels,'provenance':{'reviewed_flow_fit_points':len(replacement),
 'manual_fit_points':sum(r['split']=='fit' for r in manual['labels'])-len(replacement),
 'reserved_points_unchanged':22,'manual_annotations_sha256':digest(base),'admitted_sha256':digest(OUT/'admitted.json'),
 'limitations':'Manual inputs supply remaining fit points and all timing. Selection uses inspected development evidence; no claim of fresh validation or fully automatic observations.'}}
with (OUT/'assisted-annotations.json').open('x') as f:json.dump(merged,f,indent=2);f.write('\n')
rp=ROOT/'profiles/authored/salvage-jump.json';recipe=json.loads(rp.read_text())
for pin in [recipe['rig'],*recipe['source'].values()]:pin['path']=str((rp.parent/pin['path']).resolve())
recipe['source']['annotations']={'path':str(OUT/'assisted-annotations.json'),'sha256':digest(OUT/'assisted-annotations.json')}
recipe['name']='Salvage jump / reviewed optical-flow assisted observations'
recipe['assumptions']+=['Twelve manually inspected optical-flow proposals replace source points; remaining36 fit points and original timing remain manually supplied.']
with (OUT/'assisted-recipe.json').open('x') as f:json.dump(recipe,f,indent=2);f.write('\n')
print(json.dumps(merged['provenance'],indent=2))
