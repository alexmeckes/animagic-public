"""Normalize the fresh original mesh; retain topology/UV/material and inspect axes."""
from pathlib import Path
import sys,json,hashlib
import bpy,numpy as np
from mathutils import Vector,Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/boar_walk';ASSET=ROOT/'assets/gen/boar_walk/boar.glb'
reset_scene();objs=import_glb(ASSET);meshes=mesh_objects(objs);assert meshes and not any(o.type=='ARMATURE' for o in objs)
if len(meshes)>1:
 bpy.ops.object.select_all(action='DESELECT')
 for o in meshes:o.select_set(True)
 bpy.context.view_layer.objects.active=meshes[0];bpy.ops.object.join()
o=meshes[0];mesh=o.data;world=np.array([o.matrix_world@p.co for p in mesh.vertices]);lo=world.min(0);hi=world.max(0);scale=float(1.0/max(hi-lo));translation=np.array([(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]]);v=(world-translation)*scale
# World-space contract, no skin/morph data exists yet.
o.parent=None;o.matrix_world=Matrix.Identity(4);mesh.vertices.foreach_set('co',v.astype(np.float32).ravel());mesh.update();mesh.calc_loop_triangles();faces=np.array([t.vertices[:] for t in mesh.loop_triangles]);uv=np.array([a.uv[:] for a in mesh.uv_layers.active.data]);assert np.isfinite(v).all()
if not (OUT/'original-mesh.npz').exists():np.savez_compressed(OUT/'original-mesh.npz',vertices=v,faces=faces,uv_loops=uv)
setup_world((.78,.81,.85));setup_render(900,24);s=bpy.context.scene;s.render.resolution_y=720;add_lights();center=Vector(((v.min(0)+v.max(0))/2).tolist());extent=float(np.ptp(v,axis=0).max());cd=bpy.data.cameras.new('Review');cd.type='ORTHO';cd.ortho_scale=extent*1.5;cam=bpy.data.objects.new('Review',cd);s.collection.objects.link(cam);s.camera=cam;folder=OUT/'model-review';folder.mkdir(exist_ok=True);cameras={}
for name,vec in [('plus_x',(1,0,.15)),('minus_x',(-1,0,.15)),('plus_y',(0,1,.15)),('minus_y',(0,-1,.15)),('top',(0,0,1)),('quarter',(1,-.65,.95))]:
 direction=Vector(vec).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(folder/f'{name}.png');
 if not Path(s.render.filepath).exists():bpy.ops.render.render(write_still=True)
 cameras[name]=dict(matrix=np.array(cam.matrix_world).tolist(),ortho_scale=cd.ortho_scale,size=[900,720])

if not (OUT/'original-boar.blend').exists():bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'original-boar.blend'))
bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o;
if not (OUT/'original-boar.glb').exists():bpy.ops.export_scene.gltf(filepath=str(OUT/'original-boar.glb'),export_format='GLB',use_selection=True,export_animations=False)
(OUT/'model-preflight.json').write_text(json.dumps(dict(asset_sha256=hashlib.sha256(ASSET.read_bytes()).hexdigest(),vertices=len(v),triangles=len(faces),materials=len(mesh.materials),uv_loops=len(uv),bounds=[v.min(0).tolist(),v.max(0).tolist()],original_to_normalized=dict(scale=scale,subtract_translation=translation.tolist()),camera_center=list(center),cameras=cameras,topology='Retained; no decimation, rigging or remeshing; coordinates uniformly normalized to maximum span 1.0; source topology retained',status='needs_visual_axis_and_anatomy_review'),indent=2)+'\n')

# Floor belongs to source composition only; original export above contains the character.
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.004));floor=bpy.context.object
mat=bpy.data.materials.new('Source floor');mat.diffuse_color=(.40,.44,.49,1);floor.data.materials.append(mat)
# Elevated side three-quarter exposes far hooves without a top-down action.
direction=Vector((1,-.45,.48)).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(OUT/'source-reference.png');bpy.ops.render.render(write_still=True)
(OUT/'source-camera.json').write_text(json.dumps(dict(matrix=np.array(cam.matrix_world).tolist(),ortho_scale=cd.ortho_scale,size=[900,720],center=list(center),axes='Blender world XYZ retained after uniform normalization; elevated three-quarter camera. Anatomical facing requires visual review.'),indent=2)+'\n')
