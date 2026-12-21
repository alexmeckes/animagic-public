"""Read-only native bake inspection, including between-frame floor bounds."""
from pathlib import Path
import json
import bpy,numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/salvage_sam_jump_turn'
bpy.ops.wm.open_mainfile(filepath=str(OUT/'salvage-jump-turn.blend'))
s=bpy.context.scene;arm=next(o for o in s.objects if o.type=='ARMATURE');meshes=[o for o in s.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers)]
minimum=1e9;worst=None;quats=[]
for f in np.arange(1,145.01,.5):
 s.frame_set(int(f),subframe=float(f%1));deps=bpy.context.evaluated_depsgraph_get()
 for o in meshes:
  e=o.evaluated_get(deps);me=e.to_mesh();v=min((e.matrix_world@v.co).z for v in me.vertices);e.to_mesh_clear()
  if v<minimum:minimum=v;worst=float(f)
 if f%1==0:quats.append([list(b.rotation_quaternion) for b in arm.pose.bones])
q=np.array(quats);dots=(q[1:]*q[:-1]).sum(-1)
r=dict(armature=arm.name,bones=len(arm.data.bones),skinned_meshes=[o.name for o in meshes],action=arm.animation_data.action.name,frames=[s.frame_start,s.frame_end],fps=s.render.fps,minimum_local_quaternion_dot=float(dots.min()),minimum_mesh_z_at_half_frame_samples=minimum,worst_floor_frame=worst,units=s.unit_settings.system,unit_scale=s.unit_settings.scale_length,limits='Native file reloaded and sampled at half frames. No target-engine export, self-collision or physical contact qualification.')
(OUT/'native-inspection.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
