"""Report shape integrity and inferred-target fit separately from held-out loss."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from measure_turn_hop_pose_anchor import describe
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_predictor_adapter';B=R/'experiments/out/dog_turn_hop_stage1_overlap';S=R/'experiments/out/dog_turn_hop_spatial_guidance'
def main():
 run=json.loads((P/'run-record.json').read_text());pr=json.loads((P/'protocol.json').read_text())
 result=dict(training_ran=run['training_ran'],preflight=json.loads((P/'roundtrip-gates.json').read_text()))
 if run['training_ran']:
  before=json.loads((P/'heldout-before.json').read_text());after=json.loads((P/'heldout-after.json').read_text())
  b=np.mean([x['loss'] for x in before]);a=np.mean([x['loss'] for x in after]);result['quarter_view_flow_loss']=dict(before=float(b),after=float(a),relative_change=float(a/b-1),meaning='Same known motion, unseen camera and fixed noising draws; not unseen motion or geometry acceptance.')
  h=json.loads((S/'protocol.json').read_text())['height'];rows=[]
  for i in pr['ai_new_frames']:
   row=dict(frame=i)
   for name,path in [('baseline',B/f'independent/{i:04d}.npz'),('candidate',P/f'candidate/{i:04d}.npz')]:
    mesh=np.load(path);stats,points=describe(mesh['vertices'],mesh['faces']);row[name]=stats
    if i in [16,17,18,19]:
     target=np.load(S/f'targets/{i:04d}.npz');_,tp=describe(target['vertices'],target['faces'])
     d=[cKDTree(points).query(tp,workers=4)[0]/h,cKDTree(tp).query(points,workers=4)[0]/h]
     row[name]['inferred_prior_p95_over_height']=max(float(np.percentile(x,95)) for x in d)
   rows.append(row)
  result['ai_shapes']=rows
 result['limits']='No calibrated AI geometry or pose truth. Inferred prior agreement and component counts do not establish motion or anatomy. No tracking, rig fit or game export.'
 (P/'measurements.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
