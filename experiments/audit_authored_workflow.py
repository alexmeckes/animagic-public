"""Saved-jump parity and BVH roundtrip, without refitting or remote services."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic import bvh
from animagic.authored_motion import AuthoredMotion,Recipe,pinned_path
from animagic.rig import load_rig
from animagic.workflow import digest

OUT=ROOT/'experiments/out/salvage_authored_workflow'
recipe_path=ROOT/'profiles/authored/salvage-jump.json'
r=Recipe.model_validate_json(recipe_path.read_text())
m=AuthoredMotion(r,load_rig(pinned_path(r.rig,recipe_path.parent)))
baseline_path=ROOT/'experiments/out/salvage_jump_heading_fix/candidate.npz'
z=np.load(baseline_path);rebuilt=m.generate(z['parameters'])
parity={k:float(abs(rebuilt[k]-z[k]).max()) for k in ('R','position')}
parity['skinned_vertex_max']=float(np.linalg.norm(m.skin(rebuilt)-m.skin(z),axis=-1).max())
assert max(parity.values())<1e-12,parity
rows={}
for name in ('seed','candidate'):
 z=np.load(OUT/f'{name}.npz');motion=bvh.load(OUT/f'{name}.bvh')
 P,R=bvh.forward_kinematics(motion);ix=[motion.index(n) for n in m.rig.bone_names]
 actual={'R':R[:,ix],'position':P[:,ix]}
 rows[name]={'joint_max_error':float(abs(P[:,ix]-z['position']).max()),
             'rotation_max_error':float(abs(R[:,ix]-z['R']).max()),
             'skinned_vertex_max':float(np.linalg.norm(m.skin(actual)-m.skin(z),axis=-1).max()),
             'fps_error':float(abs(motion.fps-float(z['fps'])))}
 # Existing BVH writer uses six decimal places for rest offsets/translations.
 # Permit their accumulated quantization, but not visible pose changes.
 assert max(rows[name][k] for k in ('joint_max_error','rotation_max_error','skinned_vertex_max'))<5e-6,rows[name]
 assert rows[name]['fps_error']<1e-5
report={'saved_corrected_jump_parity':parity,'bvh_roundtrip':rows,
        'bvh_position_tolerance':5e-6,
        'bvh_tolerance_reason':'Existing six-decimal BVH offsets accumulate small hierarchy quantization.',
        'scope':'Exact reuse of existing corrected jump parameters plus fresh fit BVH reload. No new 3D truth, Blender subframe or visual acceptance.',
        'inputs':{str(p.relative_to(ROOT)):digest(p) for p in [recipe_path,baseline_path,Path(__file__),ROOT/'animagic/authored_motion.py',OUT/'seed.npz',OUT/'candidate.npz',OUT/'seed.bvh',OUT/'candidate.bvh']}}
(OUT/'integration-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
