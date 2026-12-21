"""Saved-case hand coverage, identity separation and immutable-baseline audit."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.workflow import digest
OUT=ROOT/'experiments/out/salvage_hand_reacquisition'
proposal=OUT/'proposals.json';p=json.loads(proposal.read_text());baseline=Path(p['baseline']['path']);b=json.loads(baseline.read_text())
annotation=ROOT/'experiments/out/salvage_jump/annotations.json';labels=json.loads(annotation.read_text())['labels']
indexes=[{(r['frame'],r['point']):r for r in x['proposals']} for x in [b,p]]
rows=[]
for x in labels:
 if x['point'] not in p['reacquisition']['points']:continue
 old,new=[index[(x['frame'],x['point'])] for index in indexes]
 if old['state']=='seed':continue
 rows.append(dict(frame=x['frame'],point=x['point'],split=x['split'],
  baseline_error=None if old['uv'] is None else float(np.linalg.norm(np.array(old['uv'])-x['uv'])),
  candidate_error=None if new['uv'] is None else float(np.linalg.norm(np.array(new['uv'])-x['uv']))))
unchanged=all(r==indexes[0][key] for key,r in indexes[1].items() if indexes[0][key]['state']!='gap' or r['point'] not in p['reacquisition']['points'])
assert unchanged
summary={}
for name in p['reacquisition']['points']:
 relevant=[r for r in rows if r['point']==name]
 summary[name]={'excluded_references':len(relevant),
  'before_available':sum(r['baseline_error'] is not None for r in relevant),
  'after_available':sum(r['candidate_error'] is not None for r in relevant)}
new=[r for r in p['proposals'] if r.get('reacquired') and r['state']=='proposed']
report={'method':'Foreground feature groups + robust local similarity transforms; gap-fill only; same seeds and age budget.',
 'budget':'One opt-in fixed-policy trial; no threshold sweep, added source labels or fit.',
 'new_frame_points':len(new),'reference_coverage':summary,'reference_rows':rows,
 'unchanged_existing_observations_and_non_hand_rows':unchanged,
 'visual_review':{'reviewer':'Codex agent / 2026-09-13','evidence':str(OUT/'hand-review.jpg'),
   'frames':[3,28,38,57,60,64,69,76],
   'finding':'Added samples at57,60,64,69 remain on the actor left hand. Hard takeoff/airborne hand gaps remain. Sampled inspection only; no full animation or identity-generalization approval.'},
 'limitations':['Added points come from backward propagation of an existing later reviewed seed.',
 'Cannot independently identify a fully lost hand or measure an occluded pose.',
 'One newly covered reserved reference is not a new independent benchmark.',
 'Phase proposals and all fitted animation artifacts unchanged. No GPU or paid service used.'],
 'decision':'Retain opt-in partial recovery; reject claim of fully automatic hand reacquisition.',
 'hashes':{str(x.relative_to(ROOT)):digest(x) for x in [proposal,baseline,annotation,Path(__file__),ROOT/'animagic/hand_reacquisition.py',OUT/'hand-review.jpg']}}
(OUT/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['hashes','reference_rows']},indent=2))
