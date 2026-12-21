"""Internal motion measurements for the frozen run; no ground-truth claims."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from animagic import bvh, vcache
from animagic.config import Settings
from animagic.pipeline import character_assets
from animagic.rig import load_rig
from animagic.stages.ik import foot_groups
from animagic.stages.playback import settled_end

out=Path('experiments/out/hard_jump')
s=json.loads((out/'concept.json').read_text());m=json.loads((Path(s['dir'])/'manifest.json').read_text())
rig=load_rig(character_assets(Settings(),'raccoon_fresh')['rig_data'])
v=vcache.load(m['stages']['skeletal']['outputs']['bake_npz']);verts=v['verts'];fps=float(v['fps'])
groups={}
for g in foot_groups(rig):
 p=rig.verts_world[g['vert_idx']].mean(0)
 label=('front' if p[1]<0 else 'hind')+('_positive_x' if p[0]>0 else '_negative_x')
 groups.setdefault(label,[]).extend(g['vert_idx'].tolist())
assert len(groups)==4
floor=float(rig.verts_world[:,2].min())
feet={label:verts[:,np.unique(ids)] for label,ids in groups.items()}
clearance=np.stack([v[:,:,2].min(1)-floor for v in feet.values()],axis=1)
air=np.all(clearance>.025*rig.diag,axis=1)
intervals=[];a=None
for i,on in enumerate(np.r_[air,False]):
 if on and a is None:a=i
 if not on and a is not None:
  intervals.append({'start_seconds':a/fps,'end_seconds':i/fps,'frames':i-a});a=None
r={'diag':rig.diag,'floor_z':floor,'all_paws_clearance_threshold_pct_diag':2.5,
   'inferred_airborne_intervals':intervals,
   'interpretation':'Geometry relative to the original rest floor; not video-derived ground truth or proof of contact accuracy.',
   'settled_end':settled_end(verts,fps,rig.diag),
   'feet':{name:{'vertices':len(set(groups[name])),
      'min_clearance_pct_diag':float((vv[:,:,2].min()-floor)/rig.diag*100),
      'max_minimum_clearance_pct_diag':float((vv[:,:,2].min(1).max()-floor)/rig.diag*100),
      'final_second_centroid_speed_mean_pct_diag_per_second':float(np.linalg.norm(np.diff(vv[-25:].mean(1),axis=0),axis=-1).mean()*fps/rig.diag*100)}
      for name,vv in feet.items()}}
motion=bvh.load(m['stages']['ik']['outputs']['bvh'])
P,_=bvh.forward_kinematics(motion)
root=rig.arm_to_world(P[:,0])
r['root_speed_mean_final_second_pct_diag_per_second']=float(np.linalg.norm(np.diff(root[-25:],axis=0),axis=-1).mean()*fps/rig.diag*100)
r['root_relative_settled_end']=settled_end(verts-root[:,None,:],fps,rig.diag)
(out/'motion_checks.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
