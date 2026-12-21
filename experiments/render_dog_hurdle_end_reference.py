from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_endframe';OUT.mkdir(exist_ok=True)
reset_scene();import_glb(ROOT/'experiments/out/dog_actionmesh/original-dog.glb')
# Shift the source character in the camera frame only; original transfer mesh stays frozen.
for obj in list(bpy.context.scene.objects):
 if obj.parent is None:obj.location.y-=.85
setup_world((.56,.62,.70));setup_render(1100,32);s=bpy.context.scene;s.render.resolution_y=720;add_lights()
def material(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Roughness'].default_value=.9;p.inputs['Base Color'].default_value=(*color,1);return m
floor_mat=material('Matte floor',(.30,.34,.39));blue=material('Blue static obstacle',(.015,.12,.85))
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.004));bpy.context.object.data.materials.append(floor_mat)
# Low crossbar across the dog's forward path (-Y), below knee height.
for pos,scale in [((0,-.30,.15),(.32,.025,.025)),((-.32,-.30,.075),(.025,.025,.075)),((.32,-.30,.075),(.025,.025,.075))]:
 bpy.ops.mesh.primitive_cube_add(size=2,location=pos);bpy.context.object.scale=scale;bpy.context.object.data.materials.append(blue)
center=Vector((0,-.15,.32));direction=Vector((1,-.20,.22)).normalized();cd=bpy.data.cameras.new('Locked source');cd.type='ORTHO';cd.ortho_scale=3.15;cam=bpy.data.objects.new('Locked source',cd);s.collection.objects.link(cam);s.camera=cam;cam.location=center+direction*5;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(OUT/'source-end-reference.png');bpy.ops.render.render(write_still=True)
(OUT/'source-end-camera.json').write_text(json.dumps(dict(matrix=np.array(cam.matrix_world).tolist(),ortho_scale=cd.ortho_scale,floor_z=-.004,hurdle_height=.175,source_dog_translation=[0,-.85,0]),indent=2)+'\n')
