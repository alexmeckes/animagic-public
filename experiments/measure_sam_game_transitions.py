"""Annotate the recorded Godot playback, without implying contact acceptance."""
from pathlib import Path
import json,numpy as np
p=Path(__file__).resolve().parent/'out/salvage_sam_game_suite/godot_preview'
d=json.loads((p/'transition-review.json').read_text());q=json.loads((p/'transition-joints.json').read_text());t=np.array([r['time'] for r in q]);j=np.array([r['joints'] for r in q]);step=np.linalg.norm(np.diff(j,axis=0),axis=-1).max(1)
for e in d['transitions']:
 mask=(t[1:]>=e['time'])&(t[1:]<e['time']+.3)
 e['max_joint_step_next_0_3s']=float(step[mask].max()) if mask.any() else None
d.update(p95_joint_step=float(np.percentile(step,95)),max_joint_step_time=float(t[1:][step.argmax()]),sample_count=len(t),sample_interval_min_max=[float(np.diff(t).min()),float(np.diff(t).max())],status='runtime_playback_completed_not_contact_qualified')
(p/'transition-review.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d,indent=2))
