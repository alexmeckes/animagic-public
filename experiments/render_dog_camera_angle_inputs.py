"""Render known controls with one fixed calibrated camera and exact alpha."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Matrix,Vector
from mathutils.kdtree import KDTree
ROOT=Path('/path/to/animagic');sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_camera_angle';SOURCE=ROOT/'experiments/out/dog_actionmesh_turn_hop'
truth=np.load(OUT/'truth.npz');rest=truth['rest'];cases=['side','quarter']
sequences={n:truth['vertices'] for n in cases}
reset_scene();setup_world((.63,.68,.75));setup_render(900,32);s=bpy.context.scene;s.render.resolution_y=720;s.render.film_transparent=True;s.render.image_settings.color_mode='RGBA';add_lights()
objs=import_glb(SOURCE/'original-generated.glb');o=mesh_objects(objs)[0]
pre=json.loads((SOURCE/'model-preflight.json').read_text())['original_to_normalized'];C=np.eye(4);C[:3,:3]*=pre['scale'];C[:3,3]=-np.array(pre['subtract_translation'])*pre['scale'];o.matrix_world=Matrix(C.tolist())@o.matrix_world
kd=KDTree(len(rest))
for i,p in enumerate(rest):kd.insert(p,i)
kd.balance();matches=[kd.find(o.matrix_world@x.co) for x in o.data.vertices];assert max(x[2] for x in matches)<1e-5;ix=np.array([x[1] for x in matches]);M=o.matrix_world.copy();o.parent=None;o.matrix_world=M;o.modifiers.clear()
for x in objs:
 if x!=o and x.name in bpy.data.objects:bpy.data.objects.remove(x,do_unlink=True)
inverse=np.array(M.inverted());local=lambda v:v@inverse[:3,:3].T+inverse[:3,3]
allv=np.concatenate(list(sequences.values()));lo=allv.min((0,1));hi=allv.max((0,1));center=Vector(((lo+hi)/2).tolist());extent=float(max(hi-lo))
cd=bpy.data.cameras.new('FixedControlCamera');cd.type='ORTHO';cd.ortho_scale=extent*1.55;cam=bpy.data.objects.new('FixedControlCamera',cd);s.collection.objects.link(cam);s.camera=cam
cameras={}
for name,v in sequences.items():
 direction=json.loads((OUT/'protocol.json').read_text())['cameras'][name]
 back=Vector(direction).normalized();cam.location=center+back*extent*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 cameras[name]=dict(matrix_world=np.array(cam.matrix_world).tolist(),ortho_scale=cd.ortho_scale,resolution=[900,720],center=list(center),direction=list(back),renderer='Blender '+bpy.app.version_string,exact_alpha=True)
 folder=OUT/name/'input';folder.mkdir(exist_ok=False)
 for i,p in enumerate(v):
  o.data.vertices.foreach_set('co',local(p[ix]).astype(np.float32).ravel());o.data.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
(OUT/'cameras.json').write_text(json.dumps(cameras,indent=2)+'\n')
print('Rendered62frames: identical vertices/timing, two camera views.',flush=True)
