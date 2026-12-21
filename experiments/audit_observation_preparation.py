"""Evaluate frozen proposals against manual points never used as tracking seeds."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.workflow import digest
OUT=ROOT/'experiments/out/salvage_observation_preparation'
proposals=OUT/'proposals.json';annotations=ROOT/'experiments/out/salvage_jump/annotations.json'
data=json.loads(proposals.read_text());manual=json.loads(annotations.read_text())['labels']
index={(r['frame'],r['point']):r for r in data['proposals']}
seeds=[r for r in data['proposals'] if r['state']=='seed'];rows=[]
for label in manual:
 p=index[(label['frame'],label['point'])]
 if p['state']=='seed':continue
 row={'frame':label['frame'],'point':label['point'],'split':label['split'],'state':p['state'],'sigma_px':label['sigma_px']}
 if p['uv'] is not None:row['error_px']=float(np.linalg.norm(np.array(p['uv'])-label['uv']))
 own=sorted([s for s in seeds if s['point']==label['point']],key=lambda s:s['frame'])
 left=[s for s in own if s['frame']<=label['frame']];right=[s for s in own if s['frame']>=label['frame']]
 if left and right and right[0]['frame']>left[-1]['frame']:
  a,b=left[-1],right[0];q=(label['frame']-a['frame'])/(b['frame']-a['frame']);xy=(1-q)*np.array(a['uv'])+q*np.array(b['uv'])
  row['linear_error_px']=float(np.linalg.norm(xy-label['uv']))
 rows.append(row)
def summary(rows):
 visible=[r for r in rows if 'error_px' in r];common=[r for r in visible if 'linear_error_px' in r]
 return dict(total=len(rows),proposed=len(visible),missing=len(rows)-len(visible),
  mean_px=float(np.mean([r['error_px'] for r in visible])) if visible else None,
  worst_px=max([r['error_px'] for r in visible],default=None),
  within_manual_radius=sum(r['error_px']<=r['sigma_px'] for r in visible),
  common_with_linear=len(common),common_flow_mean_px=float(np.mean([r['error_px'] for r in common])) if common else None,
  common_linear_mean_px=float(np.mean([r['linear_error_px'] for r in common])) if common else None)
known={'takeoff':24,'apex':34,'landing':44,'settle':76}
report=dict(seeds=data['seeds'],original_fit_labels=sum(r['split']=='fit' for r in manual),
 total=summary(rows),splits={s:summary([r for r in rows if r['split']==s]) for s in ['fit','heldout']},
 regions={s:summary([r for r in rows if r['point']==s]) for s in sorted({r['point'] for r in rows})},
 rows=rows,phase_comparison=[dict(name=e['name'],proposal=e['frame'],manual_prior=known[e['name']],difference=e['frame']-known[e['name']],manual_in_window=e['interval'][0]<=known[e['name']]<=e['interval'][1]) for e in data['phases']['events']],
 scope='Excluded manual coordinates loaded only after tracking and phase estimation. They are approximate source proxies; previously inspected development evidence, not new 3D truth. Settling is a low-image-activity estimate, not identical to the authored recovery knot.',
 hashes={str(p.relative_to(ROOT)):digest(p) for p in [proposals,annotations,Path(__file__)]})
(OUT/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['rows','hashes']},indent=2))
