"""Render the delivered GLB itself, including an orbiting actual-edge overlay."""
from pathlib import Path
import sys,json,math,hashlib
import numpy as np,bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import setup_world,setup_render,add_lights
BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_landing_repair'
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_showcase';OUT.mkdir(exist_ok=True)
asset=BASE/'dense/dog-dense-transfer.glb'
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.fps=6;s.render.fps_base=1
bpy.ops.import_scene.gltf(filepath=str(asset));meshes=[o for o in s.objects if o.type=='MESH'];assert len(meshes)==1 and not any(o.type=='ARMATURE' for o in s.objects)
obj=meshes[0];assert obj.data.shape_keys and obj.data.shape_keys.animation_data
setup_world((.16,.20,.27));setup_render(900,16);s.render.resolution_y=680;add_lights()
points=np.load(BASE/'dense/candidate.npz')['vertices'];lo=points.min((0,1));hi=points.max((0,1));center=Vector(((lo+hi)/2).tolist());extent=float(max(hi-lo))
cd=bpy.data.cameras.new('Asset proof camera');cd.type='ORTHO';cd.ortho_scale=extent*1.27;camera=bpy.data.objects.new('Asset proof camera',cd);s.collection.objects.link(camera);s.camera=camera
# Actual mesh-edge geometry, sharing the original morph animation.
wire=obj.copy();wire.data=obj.data.copy();wire.name='Actual triangle edges';s.collection.objects.link(wire);wire.data.materials.clear()
mat=bpy.data.materials.new('Topology cyan');mat.use_nodes=True;bs=mat.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.06,.75,.83,1);bs.inputs['Roughness'].default_value=.5;wire.data.materials.append(mat)
for poly in wire.data.polygons:poly.material_index=0
modifier=wire.modifiers.new('Actual topology','WIREFRAME');modifier.thickness=.00025;modifier.offset=1.;modifier.use_replace=True;modifier.use_even_offset=True
original_materials=list(obj.data.materials);solid=bpy.data.materials.new('Geometry base');solid.use_nodes=True;solid.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.025,.065,.09,1)
for name in ['beauty','topology']:(OUT/name).mkdir(exist_ok=False)
for i in range(121):
 frame=i/4;s.frame_set(int(frame),subframe=frame-int(frame))
 wire.hide_render=True;obj.data.materials.clear()
 for m in original_materials:obj.data.materials.append(m)
 direction=Vector((1,-.45,.25)).normalized();camera.location=center+direction*extent*4;camera.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(OUT/'beauty'/f'{i:04}.png');bpy.ops.render.render(write_still=True)
 wire.hide_render=False;obj.data.materials.clear();obj.data.materials.append(solid)
 theta=2*math.pi*i/120;direction=Vector((math.cos(theta),math.sin(theta),.32)).normalized();camera.location=center+direction*extent*4;camera.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(OUT/'topology'/f'{i:04}.png');bpy.ops.render.render(write_still=True)
print('SHOWCASE DONE')
(OUT/'render-audit.json').write_text(json.dumps(dict(asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),input='Reimported delivered GLB, not regenerated poses',frames=121,fps=24,times_seconds=[0,5],animation='Original morph weights evaluated at quarter-native-frame intervals',beauty_camera='Fixed three-quarter',topology_camera='One complete orbit, actual triangle-edge modifier over same morph animation',bone_rig=False,engine_test=False,geometry_changed=False,representation='Animated original mesh with UV texture and morph targets'),indent=2)+'\n')
