"""Full extracted-surface evaluation, separate from fitted implicit-field samples."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from measure_turn_hop_pose_anchor import describe
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_spatial_guidance';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
pr=json.loads((P/'protocol.json').read_text());height=pr['height'];rows=[]
for i in pr['optimized_frames']:
 t=np.load(P/f'targets/{i:04d}.npz');_,tp=describe(t['vertices'],t['faces']);row=dict(frame=i)
 for name,path in [('baseline',B/f'independent/{i:04d}.npz'),('candidate',P/f'independent/{i:04d}.npz')]:
  a=np.load(path);stats,points=describe(a['vertices'],a['faces'])
  distances=[cKDTree(points).query(tp,workers=4)[0]/height,cKDTree(tp).query(points,workers=4)[0]/height]
  row[name]=dict(**stats,p95_over_height=max(float(np.percentile(d,95)) for d in distances),rms_over_height=float(np.sqrt(np.mean(np.concatenate(distances)**2))))
 row['numeric_diagnostic_gate']=row['candidate']['p95_over_height']<row['baseline']['p95_over_height'] and row['candidate']['largest_component_area_fraction']>=row['baseline']['largest_component_area_fraction']-.01
 rows.append(row)
r=dict(rows=rows,numeric_diagnostic_gate=all(r['numeric_diagnostic_gate'] for r in rows),meaning='Agreement to inferred aligned shape priors and fragmentation, not true motion/anatomy. Visual review required before tracking.')
(P/'shape-measurements.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
