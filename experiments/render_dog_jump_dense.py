"""Original UV/material preserved; dense animation delivered as morph targets."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector,Matrix
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/dog_actionmesh_jump/dense';
from types import SimpleNamespace
data=np.load(OUT.parent/'original-mesh.npz');r=SimpleNamespace(verts_arm=data['vertices'].astype(float),faces=data['faces']);v=np.load(OUT/'candidate.npz')['vertices'];raw=np.load(OUT/'unconstrained.npz')['vertices']
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);s=bpy.context.scene;s.render.resolution_y=600;fps=float(json.loads((OUT.parent/'input-provenance.json').read_text())['output_fps']);assert abs(fps-round(fps))<1e-8;s.render.fps=int(round(fps));s.render.fps_base=1;add_lights()
objs=import_glb(ROOT/'assets/gen/dog_actionmesh/dog.glb');o=mesh_objects(objs)[0];pre=json.loads((OUT.parent/'model-preflight.json').read_text())['original_to_normalized'];C=np.eye(4);C[:3,:3]*=pre['scale'];C[:3,3]=-np.array(pre['subtract_translation'])*pre['scale'];o.matrix_world=Matrix(C.tolist())@o.matrix_world;mesh=o.data;rest=np.array([o.matrix_world @ x.co for x in mesh.vertices]);kd=KDTree(len(r.verts_arm))
for i,p in enumerate(r.verts_arm):kd.insert(p,i)
kd.balance();matches=[kd.find(x) for x in rest];assert max(x[2] for x in matches)<1e-5;index=np.array([x[1] for x in matches]);M=o.matrix_world.copy();o.parent=None;o.matrix_world=M;o.modifiers.clear()
for x in objs:
 if x!=o and x.name in bpy.data.objects:bpy.data.objects.remove(x,do_unlink=True)
uv_before=np.array([a.uv[:] for a in mesh.uv_layers.active.data]);faces_before=np.array([a.vertices[:] for a in mesh.polygons]);inverse=np.array(M.inverted());local=lambda p:p@inverse[:3,:3].T+inverse[:3,3]
if mesh.has_custom_normals:mesh.normals_split_custom_set(np.zeros((len(mesh.loops),3)).tolist())
lo=np.minimum(v.min((0,1)),r.verts_arm.min(0));hi=np.maximum(v.max((0,1)),r.verts_arm.max(0));center=Vector(((lo+hi)/2).tolist());extent=float(max(hi-lo));cd=bpy.data.cameras.new('Review');cd.type='ORTHO';cd.ortho_scale=extent*1.4;cam=bpy.data.objects.new('Review',cd);s.collection.objects.link(cam);s.camera=cam
for view,back in [('side',(1,0,.18)),('opposite',(-1,0,.18))]:
 back=Vector(back).normalized();cam.location=center+back*extent*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler()
 for variant,points in [('candidate',v)]:
  folder=OUT/f'{variant}-{view}';folder.mkdir(exist_ok=True)
  for i,p in enumerate(points):mesh.vertices.foreach_set('co',local(p[index]).astype(np.float32).ravel());mesh.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
mesh.vertices.foreach_set('co',local(v[0,index]).astype(np.float32).ravel());mesh.update();o.shape_key_add(name='Basis')
for i,p in enumerate(v):
 key=o.shape_key_add(name=f'Frame_{i:02d}');key.data.foreach_set('co',local(p[index]).astype(np.float32).ravel())
 for frame,value in [(max(1,i),0),(i+1,1),(min(31,i+2),0)]:
  if (i==0 and frame==1 and value==0) or (i==30 and frame==31 and value==0):continue
  key.value=value;key.keyframe_insert('value',frame=frame)
act=mesh.shape_keys.animation_data.action;act.name='Dense ActionMesh transfer - original dog surface'
for layer in act.layers:
 for strip in layer.strips:
  for bag in strip.channelbags:
   for curve in bag.fcurves:
    for key in curve.keyframe_points:key.interpolation='LINEAR'
s.frame_start=1;s.frame_end=31;s.frame_set(1);assert np.array_equal(uv_before,np.array([a.uv[:] for a in mesh.uv_layers.active.data]));assert np.array_equal(faces_before,np.array([a.vertices[:] for a in mesh.polygons]));assert len(mesh.vertices)==len(r.verts_arm)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'dog-dense-transfer.blend'));bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o
bpy.ops.export_scene.gltf(filepath=str(OUT/'dog-dense-transfer.glb'),export_format='GLB',use_selection=True,export_animations=True,export_morph=True,export_morph_normal=False,export_morph_tangent=False,export_normals=False,export_frame_range=True,export_force_sampling=True,export_anim_slide_to_zero=True)
np.save(OUT/'export-reference.npy',v[:,index]);(OUT/'render-audit.json').write_text(json.dumps(dict(vertices=len(mesh.vertices),triangles=len(mesh.polygons),frames=31,fps=float(json.loads((OUT.parent/'input-provenance.json').read_text())['output_fps']),original_uvs_exact=True,original_face_indices_exact=True,material='Original imported texture/material, no rebake',rig='No armature modifier or skeleton in this morph asset; original generated unrigged source preserved separately',camera_center=list(center),camera_scale=cd.ortho_scale,notes='Original geometry in opening pose retained; internal solver weld expanded to original vertices/UV seams; recomputed shading normals for deformed surface'),indent=2)+'\n')
