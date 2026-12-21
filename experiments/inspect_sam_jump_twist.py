"""Reload both native actions and compare integer and half-frame joint positions."""
from pathlib import Path
import json
import bpy,numpy as np
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup';O=ROOT/'experiments/out/salvage_sam_jump_twist_continuity';data=[]
for p in [B/'salvage-jump-opening-cleanup.blend',O/'salvage-jump-twist-continuity.blend']:
 bpy.ops.wm.open_mainfile(filepath=str(p));s=bpy.context.scene;arm=next(o for o in s.objects if o.type=='ARMATURE');meshes=[o for o in s.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers)];joints=[];floor=[];quats=[]
 for f in np.arange(1,145.01,.5):
  s.frame_set(int(f),subframe=float(f%1));deps=bpy.context.evaluated_depsgraph_get();joints.append([list(b.head) for b in arm.pose.bones]);minimum=1e9
  for obj in meshes:
   e=obj.evaluated_get(deps);me=e.to_mesh();minimum=min(minimum,min((e.matrix_world@v.co).z for v in me.vertices));e.to_mesh_clear()
  floor.append(minimum)
  if f%1==0:quats.append([list(b.rotation_quaternion) for b in arm.pose.bones])
 data.append(dict(joints=np.array(joints),floor=np.array(floor),quaternions=np.array(quats)))
a,b=data;dif=np.linalg.norm(b['joints']-a['joints'],axis=-1);q=b['quaternions']
r=dict(frames=145,fps=s.render.fps,bones=len(arm.data.bones),action=arm.animation_data.action.name,integer_joint_difference_max=float(dif[::2].max()),half_frame_joint_difference_max=float(dif[1::2].max()),baseline_half_frame_floor_min=float(a['floor'].min()),candidate_half_frame_floor_min=float(b['floor'].min()),floor_regression_max=float(np.maximum(a['floor']-b['floor'],0).max()),min_local_quaternion_dot=float((q[1:]*q[:-1]).sum(-1).min()),limits='Native Blender reload only; no engine roundtrip. Joint samples remain fixed, while quaternion interpolation may change intermediate joint positions slightly.')
assert r['integer_joint_difference_max']<1e-6
assert r['floor_regression_max']<1e-5
(O/'native-inspection.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
