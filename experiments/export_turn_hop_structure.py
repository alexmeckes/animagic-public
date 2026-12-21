"""Drive the actual existing SkinTokens armature, verify its skin, then export."""
from pathlib import Path
import json,sys,hashlib
import bpy,numpy as np
from mathutils import Matrix
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from animagic.rig import load_rig
from _common import reset_scene,import_glb,mesh_objects
P=R/'experiments/out/dog_turn_hop_structure'
if '--orientation' in sys.argv:P=P/'orientation'
bake_fps=192 if '--orientation' in sys.argv else 96
r=load_rig(P/'rig_data.npz');motion=np.load(P/'motion.npz');expected=np.load(P/'evaluated.npz')['vertices']
reset_scene();objs=import_glb(R/'experiments/out/dog_actionmesh/skintokens/raw_transfer.glb');arm=next(o for o in objs if o.type=='ARMATURE');o=mesh_objects(objs)[0];assert len(o.data.vertices)==len(r.weights) and o.data.shape_keys is None
arm.animation_data_clear()
for g in list(o.vertex_groups):
 if g.name in r.bone_names:o.vertex_groups.remove(g)
for j,n in enumerate(r.bone_names):
 g=o.vertex_groups.new(name=n)
 for i in np.flatnonzero(r.weights[:,j]>0):g.add([int(i)],float(r.weights[i,j]),'REPLACE')
if o.data.has_custom_normals:o.data.normals_split_custom_set(np.zeros((len(o.data.loops),3)).tolist())
s=bpy.context.scene;s.render.fps=6;s.render.fps_base=1;rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names];last={};errors=[]
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for i in range(5):
 s.frame_set(i+1)
 for j,n in enumerate(r.bone_names):
  m=np.eye(4);m[:3,:3]=motion['R'][i,j]@rest[j][:3,:3];m[:3,3]=motion['position'][i,j];arm.pose.bones[n].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
 for n in r.bone_names:
  pb=arm.pose.bones[n]
  if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
  last[n]=pb.rotation_quaternion.copy()
  for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(channel,frame=i+1,group=n)
 ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=ev.to_mesh();coords=np.array([ev.matrix_world@v.co for v in mesh.vertices]);ev.to_mesh_clear();errors.append(float(np.linalg.norm(coords-expected[i],axis=1).max()))
assert max(errors)<1e-5,errors
arm.animation_data.action.name='Turning hop - five pose anatomical diagnostic'
for layer in arm.animation_data.action.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for key in curve.keyframe_points:key.interpolation='LINEAR'
s.frame_start=1;s.frame_end=5
# Save native and intervening reference samples; these are interpolation, not
# recovered observations. Fixed96fps baking follows existing export parity lesson.
reference=[]
for j in range(41):
 f=1+j/10;s.frame_set(int(f),subframe=f-int(f));ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh();reference.append(np.array([ev.matrix_world@v.co for v in me.vertices],dtype=np.float32));ev.to_mesh_clear()
np.save(P/'export-reference60.npy',reference)
for layer in arm.animation_data.action.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for key in curve.keyframe_points:key.co.x=1+(key.co.x-1)*(bake_fps/6)
    curve.update()
s.render.fps=bake_fps;s.frame_end=int(4*bake_fps/6)+1;s.frame_set(1);arm.show_in_front=True
bpy.ops.wm.save_as_mainfile(filepath=str(P/'dog-turn-hop-structure.blend'))
bpy.ops.export_scene.gltf(filepath=str(P/'dog-turn-hop-structure.glb'),export_format='GLB',export_animations=True,export_frame_range=True,export_force_sampling=True,export_animation_mode='ACTIONS',export_anim_slide_to_zero=True)
(P/'export-record.json').write_text(json.dumps(dict(native_skin_max_error=max(errors),native_pose_errors=errors,original_source_frames=list(range(15,20)),native_fps=6,export_fps=bake_fps,duration_seconds=4/6,joints=len(r.bone_names),morphs=0,original_skin_weights_unchanged=True,representation='Original textured mesh driven by actual existing SkinTokens armature; five-pose diagnostic only.',limitations='Not full animation; no contact or target-engine qualification. Export baking resamples existing curves.'),indent=2)+'\n')
