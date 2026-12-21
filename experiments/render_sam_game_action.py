"""Render full first-output motion, bake game clip, and export the original rig."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
import bpy
from mathutils import Matrix,Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments'),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,single_armature,mesh_objects,setup_world,setup_render,add_lights,add_camera
from animagic.rig import load_rig
def skin(r,R,P):
 out=np.zeros((len(R),len(r.verts_arm),3))
 for j in range(r.n_bones):out+=r.weights[None,:,j,None]*(np.einsum('tij,vj->tvi',R[:,j],r.verts_arm-r.heads[j])+P[:,j,None])
 return out
act=sys.argv[sys.argv.index('--')+1];O=ROOT/'experiments/out/salvage_sam_game_suite'/act;a=np.load(O/'animation.npz');full=np.load(O/'full-action.npz');audit=json.loads((O/'transfer-audit.json').read_text());r=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');fps=int(a['fps'])
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb');arm=single_armature();meshes=mesh_objects(objects);arm.animation_data_clear();setup_world();setup_render(640,8);s=bpy.context.scene;s.render.resolution_y=360;s.render.fps=fps;add_lights()
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.0001));floor=bpy.context.object;floor.name='Diagnostic ground'
if act=='use':
 prop=audit['prop'];center=np.array(prop['button_center']);radius=prop['button_radius'];bpy.ops.mesh.primitive_cube_add(size=1,location=(center[0],center[1],center[2]/2));console=bpy.context.object;console.name='Fixed game console';console.dimensions=(prop['console_width'],prop['console_depth'],center[2]);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);m=bpy.data.materials.new('Console charcoal');m.use_nodes=True;m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.08,.10,.12,1);console.data.materials.append(m)
 bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,radius=radius,location=center.tolist());button=bpy.context.object;button.name='Fixed interaction target';button.scale.z=.35;m=bpy.data.materials.new('Button red');m.use_nodes=True;m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.7,.02,.02,1);button.data.materials.append(m)
V=skin(r,full['R'],full['position']);points=V[:,::12].reshape(-1,3)
if act=='use':points=np.vstack([points,np.array(audit['prop']['button_center'])])
center=Vector(((points.min(0)+points.max(0))/2).tolist());cameras={name:add_camera(center,Vector(direction),float(np.linalg.norm(np.ptp(points,axis=0))),points=points,margin=1.15) for name,direction in [('side',(3,-1.2,1.1)),('other',(-1.5,-3,1.0))]}
rest={n:np.array(arm.data.bones[n].matrix_local) for n in a['bone_names']};names=list(a['bone_names'])
def pose(R,P):
 for j,n in enumerate(names):
  m=np.eye(4);m[:3,:3]=R[j]@rest[n][:3,:3];m[:3,3]=P[j];arm.pose.bones[n].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
def minimum():
 deps=bpy.context.evaluated_depsgraph_get();result=1e9
 for obj in meshes:
  e=obj.evaluated_get(deps);m=e.to_mesh();result=min(result,min((e.matrix_world@v.co).z for v in m.vertices));e.to_mesh_clear()
 return result
# Full motion is rendered directly, without adding another action to GLB export.
for view,cam in cameras.items():
 folder=O/('full_'+view);folder.mkdir(exist_ok=True);s.camera=cam
 for i in range(len(full['R'])):
  pose(full['R'][i],full['position'][i]);s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
# Game clip contains native loop endpoint or complete one-shot.
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
last={};T=len(a['R']);s.frame_start=1;s.frame_end=T
for i in range(T):
 s.frame_set(i+1);pose(a['R'][i],a['position'][i])
 for n in names:
  pb=arm.pose.bones[n]
  if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
  last[n]=pb.rotation_quaternion.copy()
  for path in ['location','rotation_quaternion','scale']:pb.keyframe_insert(data_path=path,frame=i+1,group=n)
arm.animation_data.action.name=act
for layer in arm.animation_data.action.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for k in curve.keyframe_points:k.interpolation='LINEAR'
errors=[];mins=[]
for i in range(T):
 s.frame_set(i+1);bpy.context.view_layer.update();errors.append(float(abs(np.array([arm.pose.bones[n].head[:] for n in names])-a['position'][i]).max()));mins.append(minimum())
assert max(errors)<1e-5
half=[]
for i in range(T-1):s.frame_set(i+1,subframe=.5);bpy.context.view_layer.update();half.append(minimum())
for view,cam in cameras.items():
 folder=O/('game_'+view);folder.mkdir(exist_ok=True);s.camera=cam
 for i in range(T):
  s.frame_set(i+1);s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
 for mode in ['full','game']:
  subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(O/(mode+'_'+view)/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/(mode+'_'+view+'.mp4'))],check=True)
s.frame_set(1);s.camera=cameras['other'];bpy.ops.wm.save_as_mainfile(filepath=str(O/(act+'.blend')))
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True)
for obj in meshes:obj.select_set(True)
bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(O/(act+'.glb')),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_animation_mode='ACTIONS',export_anim_slide_to_zero=True,export_all_influences=True,export_frame_range=True,export_force_sampling=True)
(O/'render-audit.json').write_text(json.dumps(dict(frames=T,source_frames=len(full['R']),fps=fps,baked_joint_max_error=max(errors),integer_floor_min=min(mins),half_frame_floor_min=min(half),cameras={k:np.array(v.matrix_world).tolist() for k,v in cameras.items()},native_action=act,glb_exported=True,limits='Native Blender key/half-frame inspection. Console is a preview prop, excluded from character GLB. Engine roundtrip, contact and collision checks separate.'),indent=2)+'\n')
