"""Actual SkinTokens armature playback, frozen dense comparison, skeletal GLB export."""
from pathlib import Path
import sys,json,hashlib
import bpy,numpy as np
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights,import_glb,mesh_objects
from animagic.rig import load_rig
BASE=ROOT/'experiments/out/dog_actionmesh_jump';OUT=BASE/'skeletal';FIT=BASE/'paw_orientation'
r=load_rig(OUT/'rig_data.npz');motion=np.load(FIT/'motion.npz');surface=np.load(FIT/'evaluated.npz');target=surface['target'];expected=surface['vertices']
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);s=bpy.context.scene;s.render.resolution_y=600;fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']);assert abs(fps-round(fps))<1e-8;s.render.fps=int(round(fps));s.render.fps_base=1
add_lights();objs=import_glb(ROOT/'experiments/out/dog_actionmesh/skintokens/raw_transfer.glb');arm=next(o for o in objs if o.type=='ARMATURE');meshes=mesh_objects(objs);assert len(meshes)==1;o=meshes[0];assert o.data.shape_keys is None;arm.animation_data_clear()
# Apply only the frozen, index-matched corrected skin to the original imported mesh.
assert len(o.data.vertices)==len(r.weights)
for g in list(o.vertex_groups):
 if g.name in r.bone_names:o.vertex_groups.remove(g)
for j,n in enumerate(r.bone_names):
 g=o.vertex_groups.new(name=n)
 for i in np.flatnonzero(r.weights[:,j]>0):g.add([int(i)],float(r.weights[i,j]),'REPLACE')
rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names];reference=o.copy();reference.data=o.data.copy();reference.parent=None;reference.matrix_world=Matrix.Identity(4);reference.modifiers.clear();s.collection.objects.link(reference)
for obj in [o,reference]:
 if obj.data.has_custom_normals:obj.data.normals_split_custom_set(np.zeros((len(obj.data.loops),3)).tolist())
reference.name='Frozen dense reference';arm.show_in_front=True;arm.data.display_type='OCTAHEDRAL'
last={};actual=[];maxerror=0
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for i in range(31):
 s.frame_set(i+1)
 for j,n in enumerate(r.bone_names):
  M=np.eye(4);M[:3,:3]=motion['R'][i,j]@rest[j][:3,:3];M[:3,3]=motion['position'][i,j];arm.pose.bones[n].matrix=Matrix(M.tolist());bpy.context.view_layer.update()
 for n in r.bone_names:
  pb=arm.pose.bones[n]
  if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
  last[n]=pb.rotation_quaternion.copy()
  for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(channel,frame=i+1,group=n)
 dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);m=ev.to_mesh();coords=np.array([ev.matrix_world@v.co for v in m.vertices]);ev.to_mesh_clear();assert coords.shape==expected[i].shape
 actual.append(coords);maxerror=max(maxerror,float(np.linalg.norm(coords-expected[i],axis=1).max()))
assert maxerror<1e-5,f'Skin evaluation mismatch: {maxerror}'
arm.animation_data.action.name='SkinTokens dog - fit to dense jump'
for layer in arm.animation_data.action.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for key in curve.keyframe_points:key.interpolation='LINEAR'
s.frame_start=1;s.frame_end=31;s.frame_set(1)
center=Vector(json.loads((BASE/'dense/render-audit.json').read_text())['camera_center']);cd=bpy.data.cameras.new('Three quarter review');cd.type='ORTHO';cd.ortho_scale=max(1.03,float(np.ptp(target,axis=(0,1)).max())*1.45);cam=bpy.data.objects.new('Three quarter review',cd);s.collection.objects.link(cam);s.camera=cam;projections={}
for view,vec in [('front_left',(1,-.7,.30)),('front_right',(-1,-.7,.30))]:
 back=Vector(vec).normalized();cam.location=center+back*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler();projections[view]=[]
 for actor in ['dense','skeletal']:
  folder=FIT/f'{actor}-{view}';folder.mkdir(exist_ok=True);reference.hide_render=actor!='dense';o.hide_render=actor!='skeletal'
  for i in range(31):
   s.frame_set(i+1);reference.data.vertices.foreach_set('co',target[i].astype(np.float32).ravel());reference.data.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
   if actor=='skeletal':
    pairs=[]
    for n in r.bone_names:
     pb=arm.pose.bones[n];pair=[]
     if pb.parent is None:continue
     for p in [pb.parent.head,pb.head]:
      q=world_to_camera_view(s,cam,arm.matrix_world@p);pair.append([float(q.x)*720,(1-float(q.y))*600])
     pairs.append(pair)
    projections[view].append(pairs)
bpy.data.objects.remove(reference,do_unlink=True);o.hide_render=False;s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(FIT/'dog-skintokens-jump.blend'))
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True);o.select_set(True);bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(FIT/'dog-skintokens-jump.glb'),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_morph=False,export_frame_range=True,export_force_sampling=True,export_anim_slide_to_zero=True,export_all_influences=True)
np.save(FIT/'export-reference.npy',np.array(actual));(FIT/'skeleton-projections.json').write_text(json.dumps(projections)+'\n')
(FIT/'render-review.json').write_text(json.dumps(dict(blender_skin_vs_fit_max_error=maxerror,frames=31,fps=float(json.loads((BASE/'input-provenance.json').read_text())['output_fps']),bones=len(r.bone_names),mesh_vertices=len(o.data.vertices),triangles=sum(len(p.vertices)-2 for p in o.data.polygons),morphs=0,skin='Unchanged corrected dog SkinTokens skeleton/weights from trot; front-paw orientation fit; root and other joints frozen',views=['front_left','front_right'],limitations='Blender native playback only; no contact or other-action qualification'),indent=2)+'\n')
print('SKIN_RENDER_MATCH',maxerror,flush=True)
