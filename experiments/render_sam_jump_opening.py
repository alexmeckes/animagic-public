"""Render bounded opening cleanup on the original cameras, preserving the later frames."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
import bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'experiments/out/salvage_sam_jump_turn';O=ROOT/'experiments/out/salvage_sam_jump_opening_cleanup'
bpy.ops.wm.open_mainfile(filepath=str(B/'salvage-jump-turn.blend'))
a=np.load(O/'animation.npz');R=a['R'];P=a['position'];names=list(a['bone_names']);T=len(R)
scene=bpy.context.scene;arm=next(o for o in scene.objects if o.type=='ARMATURE');meshes=[o for o in scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers)]
assert meshes
inventory={'armature':arm.name,'bones':len(arm.data.bones),'meshes':[o.name for o in meshes],'units':scene.unit_settings.system,'unit_scale':scene.unit_settings.scale_length,'armature_matrix_world':np.array(arm.matrix_world).tolist(),'skin_modifiers':{o.name:[m.type for m in o.modifiers] for o in meshes}}
arm.animation_data_clear();rest={n:np.array(arm.data.bones[n].matrix_local) for n in names};last={}
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for i in range(T):
 scene.frame_set(i+1)
 for j,n in enumerate(names):
  m=np.eye(4);m[:3,:3]=R[i,j]@rest[n][:3,:3];m[:3,3]=P[i,j];pb=arm.pose.bones[n];pb.matrix=Matrix(m.tolist());bpy.context.view_layer.update()
  if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
  last[n]=pb.rotation_quaternion.copy()
  for path in ['location','rotation_quaternion','scale']:pb.keyframe_insert(data_path=path,frame=i+1,group=n)
action=arm.animation_data.action;action.name='SAM Two Jumps - bounded opening cleanup'
for layer in action.layers:
 for strip in layer.strips:
  for cb in strip.channelbags:
   for fc in cb.fcurves:
    for key in fc.keyframe_points:key.interpolation='LINEAR'
errors=[];mins=[]
def mesh_min():
 deps=bpy.context.evaluated_depsgraph_get();v=1e9
 for o in meshes:
  eo=o.evaluated_get(deps);me=eo.to_mesh();v=min(v,min((eo.matrix_world@x.co).z for x in me.vertices));eo.to_mesh_clear()
 return v
for i in range(T):
 scene.frame_set(i+1);bpy.context.view_layer.update();errors.append(float(abs(np.array([arm.pose.bones[n].head[:] for n in names])-P[i]).max()));mins.append(mesh_min())
assert max(errors)<1e-5 and min(mins)>-1e-4
submins=[]
for frame in np.arange(1.5,73,.5):
 scene.frame_set(int(frame),subframe=float(frame%1));bpy.context.view_layer.update();submins.append(mesh_min())
assert min(submins)>-1e-4
baseaudit=json.loads((B/'render-audit.json').read_text());cameras={}
for view in ['side','other']:
 expected=np.array(next(v for v in baseaudit['views'] if v['actor']=='adapted' and v['view']==view)['camera'])
 candidates=[o for o in scene.objects if o.type=='CAMERA'];cam=min(candidates,key=lambda o:np.abs(np.array(o.matrix_world)-expected).max());assert np.abs(np.array(cam.matrix_world)-expected).max()<1e-6;cameras[view]=cam
 folder=O/('adapted_'+view);folder.mkdir(exist_ok=True);scene.camera=cam
 for i in range(T):
  dst=folder/f'{i:04d}.png'
  if i>=72:
   if not dst.exists():dst.symlink_to(B/('adapted_'+view)/dst.name)
  else:
   scene.frame_set(i+1);scene.render.filepath=str(dst);bpy.ops.render.render(write_still=True)
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/('adapted_'+view+'.mp4'))],check=True)
scene.camera=cameras['other'];scene.frame_start=1;scene.frame_end=T;scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(O/'salvage-jump-opening-cleanup.blend'))
(O/'render-audit.json').write_text(json.dumps(dict(inventory=inventory,frames=T,fps=24,baked_joint_max_error=max(errors),actual_mesh_min_z=min(mins),opening_half_frame_min_z=min(submins),interpolation='LINEAR with quaternion sign continuity',cameras_matched=True,unchanged_render_reused_from=72,limits='Native Blender pose/floor checks, including half frames on the changed opening only; no engine roundtrip or self-collision/deformation acceptance.'),indent=2)+'\n')
