"""Grounded, wider source composition for a traveling spider walk."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,import_glb,setup_world,setup_render,add_lights
P=R/'experiments/out/spider_walk_v2';P.mkdir(exist_ok=True)
reset_scene();objs=import_glb(R/'experiments/out/spider_walk/original-spider.glb')
for o in objs:
 if o.parent is None:o.location.y+=.32
setup_world((.72,.76,.81));setup_render(1024,32);s=bpy.context.scene;s.render.resolution_y=1024;add_lights()
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.006));floor=bpy.context.object;mat=bpy.data.materials.new('Matte warm gray floor');mat.use_nodes=True;mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.35,.37,.40,1);mat.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.85;floor.data.materials.append(mat)
# Fixed visible ground markers provide a world reference without confusing the legs.
line=bpy.data.materials.new('Subtle floor lines');line.use_nodes=True;line.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.20,.22,.25,1)
for axis in (0,1):
 for n in range(-8,9):
  bpy.ops.mesh.primitive_cube_add(size=1,location=((n*.4,0,-.004) if axis==0 else (0,n*.4,-.004)));o=bpy.context.object;o.dimensions=((.002,8,.001) if axis==0 else (8,.002,.001));o.data.materials.append(line)
cd=bpy.data.cameras.new('Fixed source');cd.type='ORTHO';cd.ortho_scale=2.1;cam=bpy.data.objects.new('Fixed source',cd);s.collection.objects.link(cam);s.camera=cam;center=Vector((0,0,.2));direction=Vector((.18,-1,2.4)).normalized();cam.location=center+direction*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(P/'source-reference.png');bpy.ops.render.render(write_still=True)
(P/'source-camera.json').write_text(json.dumps(dict(matrix=np.array(cam.matrix_world).tolist(),ortho_scale=2.1,size=[1024,1024],model_translation=[0,.32,0],floor_z=-.006,grid_spacing=.4,meaning='Rendered original static mesh, floor and travel space; no motion was preanimated.'),indent=2))
