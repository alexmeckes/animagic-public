"""Native-frame comparison and original-skeleton export, with original materials."""
from pathlib import Path
import sys,json
import numpy as np,bpy
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights,import_glb,mesh_objects
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/raccoon_actionmesh_landmarks';RAW=ROOT/'experiments/out/raccoon_actionmesh'
r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');motion=np.load(OUT/'motion.npz');obs=np.load(OUT/'observations.npz');target=np.load(OUT/'geometry.npz')['vertices'];source=np.load(RAW/'output/deformations_vertices.npy')*float(obs['scale'])+r.heads[0]-obs['source_reference'][0]*float(obs['scale']);source[:,:,2]+=float(obs['opening_lift']);sourcej=obs['source_joints']*float(obs['scale'])+r.heads[0]-obs['source_reference'][0]*float(obs['scale']);sourcej[:,:,2]+=float(obs['opening_lift']);faces=np.load(RAW/'output/deformations_faces.npy')
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);s=bpy.context.scene;s.render.resolution_y=600;s.render.fps=8;add_lights()
objs=import_glb(ROOT/'runs/raccoon-fresh/rig/rigged.glb');arm=next(o for o in objs if o.type=='ARMATURE');arm.animation_data_clear();meshes=mesh_objects(objs);rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names]
m=bpy.data.meshes.new('ActionMeshRaw');m.from_pydata(source[0].tolist(),[],faces.tolist());m.update();obj=bpy.data.objects.new('ActionMesh raw surface',m);s.collection.objects.link(obj)
mat=bpy.data.materials.new('Blue clay');mat.diffuse_color=(.14,.35,.62,1);mat.use_nodes=True;node=mat.node_tree.nodes.get('Principled BSDF');node.inputs['Base Color'].default_value=mat.diffuse_color;node.inputs['Roughness'].default_value=.65;obj.data.materials.append(mat)
for f in m.polygons:f.use_smooth=True
lo=np.minimum(source.min((0,1)),target.min((0,1)));hi=np.maximum(source.max((0,1)),target.max((0,1)));center=Vector(((lo+hi)/2).tolist());extent=float(max(hi-lo))
cd=bpy.data.cameras.new('Review');cd.type='ORTHO';cd.ortho_scale=extent*1.4;cam=bpy.data.objects.new('Review',cd);s.collection.objects.link(cam);s.camera=cam
maxerror=0
def pose(i):
 global maxerror
 for j,n in enumerate(r.bone_names):
  M=np.eye(4);M[:3,:3]=motion['R'][i,j]@rest[j][:3,:3];M[:3,3]=motion['position'][i,j];arm.pose.bones[n].matrix=Matrix(M.tolist());bpy.context.view_layer.update()
 maxerror=max(maxerror,float(abs(np.array([arm.pose.bones[n].head[:] for n in r.bone_names])-motion['position'][i]).max()));assert maxerror<1e-5
projections={}
for view,back in [('side',(1,0,.18)),('opposite',(-1,0,.18))]:
 back=Vector(back).normalized();cam.location=center+back*extent*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();projections[view]=[]
 for actor in ['source','target']:
  folder=OUT/f'{actor}-{view}';folder.mkdir(exist_ok=False);obj.hide_render=actor!='source'
  for o in meshes:o.hide_render=actor!='target'
  for i in range(31):
   if actor=='source':m.vertices.foreach_set('co',source[i].astype(np.float32).ravel());m.update()
   else:pose(i)
   s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
   if actor=='source':
    q=[world_to_camera_view(s,cam,Vector(p)) for p in sourcej[i]];projections[view].append([[float(p.x)*720,(1-float(p.y))*600] for p in q])
(OUT/'landmark-projections.json').write_text(json.dumps(projections)+'\n')
bpy.data.objects.remove(obj,do_unlink=True)
for o in meshes:o.hide_render=False
last={}
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for i in range(31):
 s.frame_set(i+1);pose(i)
 for n in r.bone_names:
  pb=arm.pose.bones[n]
  if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
  last[n]=pb.rotation_quaternion.copy()
  for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(channel,frame=i+1,group=n)
arm.animation_data.action.name='ActionMesh Sol landmarks - raccoon walk'
for layer in arm.animation_data.action.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for key in curve.keyframe_points:key.interpolation='LINEAR'
s.frame_start=1;s.frame_end=31;s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'raccoon-landmark-transfer.blend'))
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True)
for o in meshes:o.select_set(True)
bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(OUT/'raccoon-landmark-transfer.glb'),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_animation_mode='ACTIONS',export_anim_slide_to_zero=True,export_all_influences=True,export_frame_range=True,export_force_sampling=True)
(OUT/'render-audit.json').write_text(json.dumps(dict(joint_max_error=maxerror,frames=31,fps=8,source_scale=float(obs['scale']),camera_ortho_scale=cd.ortho_scale,camera_center=list(center),views=['side','opposite'],skin='Original raccoon GLB, same skeleton, skin weights and materials. No new rigging.',limits='Native 8fps with quaternion sign continuity. No smoothing or contact solve. Source preview scaled and translated once for comparison; geometry unchanged.'),indent=2)+'\n')
