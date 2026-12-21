"""Export the actual generated SkinTokens armature, with native/subframe references."""
from pathlib import Path
import os
import sys,json
import bpy,numpy as np
from mathutils import Matrix
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects
from animagic.rig import load_rig
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')));O=P/'fit';r=load_rig(P/'skintokens/calibrated/reimported-rig.npz');motion=np.load(O/'motion.npz');expected=np.load(O/'evaluated.npz')['vertices'];reset_scene();objs=import_glb(P/'skintokens/calibrated/rigged-spider.glb');arm=next(o for o in objs if o.type=='ARMATURE');o=mesh_objects(objs)[0];assert o.data.shape_keys is None;arm.animation_data_clear();arm.show_in_front=True;arm.data.display_type='OCTAHEDRAL';s=bpy.context.scene;s.render.fps=6;rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names];last={};actual=[]
native_fps=int(motion['fps']);native_count=len(motion['R']);duration=(native_count-1)/native_fps;export_count=round(duration*60)+1
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
def coords():
 ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh();v=np.array([ev.matrix_world@p.co for p in me.vertices]);ev.to_mesh_clear();return v
for i in range(native_count):
 s.frame_set(i+1)
 for j,n in enumerate(r.bone_names):
  M=np.eye(4);M[:3,:3]=motion['R'][i,j]@rest[j][:3,:3];M[:3,3]=motion['position'][i,j];arm.pose.bones[n].matrix=Matrix(M.tolist());bpy.context.view_layer.update()
 for n in r.bone_names:
  pb=arm.pose.bones[n]
  if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
  last[n]=pb.rotation_quaternion.copy()
  for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(channel,frame=i+1,group=n)
 actual.append(coords())
error=float(np.linalg.norm(np.array(actual)-expected,axis=-1).max());assert error<1e-5,error
arm.animation_data.action.name=os.environ.get('ANIMAGIC_SPIDER_ACTION','Spider_Walk_Recovered_5s')
for layer in arm.animation_data.action.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for key in curve.keyframe_points:key.interpolation='LINEAR';key.co.x=1+(key.co.x-1)*(60/native_fps)
    curve.update()
s.render.fps=60;s.frame_start=1;s.frame_end=export_count;reference=[]
for frame in range(export_count):s.frame_set(frame+1);reference.append(coords())
np.save(O/'reference60.npy',np.array(reference,dtype=np.float32));reference120=[]
for sample in range(round(duration*120)+1):
 frame=1+sample/2;s.frame_set(int(frame),subframe=frame-int(frame));reference120.append(coords())
np.save(O/'reference120.npy',np.array(reference120,dtype=np.float32));s.frame_set(1);bpy.ops.wm.save_as_mainfile(filepath=str(P/'spider-walk.blend'));bpy.ops.object.select_all(action='DESELECT');arm.select_set(True);o.select_set(True);bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(P/'spider-walk.glb'),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_morph=False,export_frame_range=True,export_force_sampling=True,export_anim_slide_to_zero=True,export_all_influences=True,export_optimize_animation_size=False)
(O/'export.json').write_text(json.dumps(dict(native_skin_vs_fit_max_error=error,native_fps=native_fps,export_fps=60,export_duration=duration,bones=r.n_bones,morphs=0,representation='Original surface/materials driven by calibrated SkinTokens bones, fixed bone lengths; no dense residual or morph animation.',loop=os.environ.get('ANIMAGIC_SPIDER_LOOP_NOTE','Unqualified; recovered clip')),indent=2)+'\n')
print('Bone-driven export saved; native parity',error)
