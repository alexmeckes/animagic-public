"""Freeze estimates, then evaluate control truth and missing-coverage diagnostics."""
from collections import Counter
import json
import numpy as np
from dog_torso_heading import OUT,ROOT,sha,write

frozen={n:sha(OUT/n) for n in ['protocol.json','control-heading.json','ai-heading.json']}
truth=np.load(ROOT/'experiments/out/dog_actionmesh_rotation_control/combined/truth.npz')['root_rotation']
gt=np.rad2deg(np.arctan2(truth[:,1,0],truth[:,0,0]))
result={}
for case in ['control','ai']:
    data=json.loads((OUT/f'{case}-heading.json').read_text());audit=json.loads((OUT/f'{case}-candidate-audit.json').read_text())
    accepted=[r for r in data['rows'] if r['accepted']];errors=[]
    if case=='control':errors=[float((r['absolute_yaw_degrees']-gt[r['frame']]+180)%360-180) for r in accepted]
    result[case]=dict(accepted_frames=[r['frame'] for r in accepted],accepted_count=len(accepted),coverage_fraction=len(accepted)/31,
        missing_frames=data['missing_frames'],gate_decisions=dict(Counter(r['reason'] for r in data['rows'])),
        candidate_failure_counts=dict(Counter(c['reason'] for row in audit for c in row)),
        accepted_yaw=[dict(frame=r['frame'],yaw=r['absolute_yaw_degrees'],inliers=r['best_candidate']['inliers'],rmse=r['best_candidate']['rmse']) for r in accepted],
        known_angle_errors=errors if case=='control' else None,
        mean_absolute_angle_error_degrees=float(np.mean(abs(np.array(errors)))) if errors else None,
        max_absolute_angle_error_degrees=float(max(abs(np.array(errors)))) if errors else None,
        full_track_qualification=False if len(accepted)<31 else 'requires_visual_and_accuracy_review')
report=dict(frozen_estimates_before_truth=frozen,cases=result,limits='Accepted-only error cannot waive missing frames. No true AI-video angle; source-facing review remains separate. Experimental gates, no calibrated confidence.',services='Local only; no new recovery or skinning')
write('evaluation.json',report)
assert all(sha(OUT/n)==h for n,h in frozen.items())
print(json.dumps(result,indent=2))
