"""Combine the five reviewed game test actions on one unchanged character rig."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'animagic/blender'))
from _common import reset_scene,import_glb,single_armature,mesh_objects
O=Path(sys.argv[sys.argv.index('--')+1]).resolve() if '--' in sys.argv else ROOT/'experiments/out/salvage_sam_game_suite';fps=int(np.load(O/'walk/animation.npz')['fps']);reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb');arm=single_armature();meshes=mesh_objects(objects);s=bpy.context.scene;s.render.fps=fps;actions={};bounds={}
walk=np.load(O/'walk/full-action.npz');idle=dict(R=np.repeat(walk['R'][0:1],fps+1,axis=0),position=np.repeat(walk['position'][0:1],fps+1,axis=0),bone_names=walk['bone_names'],fps=float(fps))
(O/'idle').mkdir(exist_ok=True);np.savez_compressed(O/'idle/animation.npz',**idle)
for name in ['idle','walk','run','jump','use']:
 a=idle if name=='idle' else np.load(O/name/'animation.npz');names=list(a['bone_names']);arm.animation_data_clear();rest={n:np.array(arm.data.bones[n].matrix_local) for n in names};last={}
 for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
 for i in range(len(a['R'])):
  s.frame_set(i+1)
  for j,n in enumerate(names):
   m=np.eye(4);m[:3,:3]=a['R'][i,j]@rest[n][:3,:3];m[:3,3]=a['position'][i,j];pb=arm.pose.bones[n];pb.matrix=Matrix(m.tolist());bpy.context.view_layer.update()
   if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
   last[n]=pb.rotation_quaternion.copy()
   for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(data_path=channel,frame=i+1,group=n)
 action=arm.animation_data.action;action.name=name;action.use_fake_user=True
 for layer in action.layers:
  for strip in layer.strips:
   for bag in strip.channelbags:
    for curve in bag.fcurves:
     for key in curve.keyframe_points:key.interpolation='LINEAR'
 actions[name]=action;bounds[name]=len(a['R'])
arm.animation_data.action=actions['idle'];s.frame_start=1;s.frame_end=max(bounds.values());s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(O/'salvage-game-suite.blend'));bpy.ops.object.select_all(action='DESELECT');arm.select_set(True)
for m in meshes:m.select_set(True)
bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(O/'salvage-game-suite.glb'),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_animation_mode='ACTIONS',export_anim_slide_to_zero=True,export_all_influences=True,export_frame_range=False,export_force_sampling=True)
(O/'assembly.json').write_text(json.dumps(dict(actions=bounds,fps=fps,idle_source='First recovered walk pose held for one second; explicit game idle reference, no extra inference',skin='Original conditioned rig and materials',limits='Unqualified suite test export until runtime and visual checks'),indent=2)+'\n')
