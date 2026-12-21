from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_actionmesh_bow_ground';OUT.mkdir(exist_ok=True)
reset_scene();import_glb(ROOT/'experiments/out/dog_actionmesh/original-dog.glb');setup_world((.56,.62,.70));setup_render(900,32);s=bpy.context.scene;s.render.resolution_y=720;add_lights()
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.004));floor=bpy.context.object;floor.name='Stationary visible support floor'
m=bpy.data.materials.new('Matte floor');m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Roughness'].default_value=.95;p.inputs['Base Color'].default_value=(.30,.34,.39,1);floor.data.materials.append(m)
center=Vector((0,0,.27));direction=Vector((1,-.22,.20)).normalized();cd=bpy.data.cameras.new('Locked source');cd.type='ORTHO';cd.ortho_scale=1.38;cam=bpy.data.objects.new('Locked source',cd);s.collection.objects.link(cam);s.camera=cam;cam.location=center+direction*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(OUT/'source-reference.png');bpy.ops.render.render(write_still=True)
(OUT/'source-camera.json').write_text(json.dumps(dict(matrix=np.array(cam.matrix_world).tolist(),ortho_scale=cd.ortho_scale,floor_z=-.004,description='Same original model; visible matte floor and contact shadows; slightly more elevated view to reveal support.'),indent=2)+'\n')
