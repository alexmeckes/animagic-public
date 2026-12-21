from pathlib import Path
import json,numpy as np
from animagic.rig import load_rig
from animagic.reference_motion import retarget
from animagic.stages.motion_quality import sha256
out=Path('experiments/out/salvage_motion_prior');rig=load_rig('runs/salvage-pear/rig/rig_data.npz');source=np.load(out/'reference/source_motion.npz')
mapping={'Hip':'Hips','Waist':'Abdomen','Spine01':'Torso','Spine02':'Torso','Head':'Head'}
segments=[]
for s in 'LR':
 mapping.update({s+'_Clavicle':'Shoulder.'+s,s+'_Foot':'Foot.'+s,s+'_HandRepair':'Palm2.'+s})
 for a,b,sa,sb in [('Thigh','Calf','UpperLeg','LowerLeg'),('Calf','Foot','LowerLeg','Foot')]:segments.append((s+'_'+a,s+'_'+b,sa+'.'+s,sb+'.'+s))
for s in 'LR':
 for a,b,sa,sb in [('Upperarm','ForearmRepair','UpperArm','LowerArm'),('ForearmRepair','HandRepair','LowerArm','Palm2')]:segments.append((s+'_'+a,s+'_'+b,sa+'.'+s,sb+'.'+s))
local,root,report=retarget(rig,source,mapping,segments,['UpperLeg.L','UpperLeg.R'])
np.savez_compressed(out/'robot_prior.npz',local=local,root=root,period_frames=source['period_frames'],fps=24.,bone_names=np.array(rig.bone_names))
report.update(inputs={str(p):sha256(p) for p in [out/'reference/RobotExpressive.glb',out/'reference/source_motion.npz',Path('runs/salvage-pear/rig/rig_data.npz')]},assumptions='Rest direction corrections with target bone lengths; independent action prior, no video/truth fitting. Foot placement and binding remain unqualified.')
(out/'retarget.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
