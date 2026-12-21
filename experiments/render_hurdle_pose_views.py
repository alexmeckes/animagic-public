"""Inspect pre-jump limb separation from an additional fixed three-quarter view."""
from pathlib import Path
import argparse
import sys
import numpy as np
import bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights

p=argparse.ArgumentParser();p.add_argument('--case',choices=['centered','foreground'],required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
out=ROOT/f'experiments/out/dog_actionmesh_hurdle_{a.case}'
v=np.load(out/'output/deformations_vertices.npy');f=np.load(out/'output/deformations_faces.npy')
folder=out/'pose-threequarter';folder.mkdir(exist_ok=False)
reset_scene();setup_world((.63,.68,.75));setup_render(900,16);add_lights()
s=bpy.context.scene;s.render.resolution_y=700
mesh=bpy.data.meshes.new('raw');mesh.from_pydata(v[0].tolist(),[],f.tolist());mesh.update()
obj=bpy.data.objects.new('Raw surface',mesh);s.collection.objects.link(obj)
mat=bpy.data.materials.new('Blue');mat.use_nodes=True;mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.14,.35,.62,1);mesh.materials.append(mat)
for face in mesh.polygons:face.use_smooth=True
center=Vector(((v.min((0,1))+v.max((0,1)))/2).tolist());extent=float(np.ptp(v.reshape(-1,3),axis=0).max())
data=bpy.data.cameras.new('Fixed three-quarter diagnostic');data.type='ORTHO';data.ortho_scale=extent*1.45
cam=bpy.data.objects.new('Camera',data);s.collection.objects.link(cam);s.camera=cam
direction=Vector((1,-.45,.25)).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
for i in [0,7,8,9,10,11,14,17,30]:
    mesh.vertices.foreach_set('co',v[i].astype(np.float32).ravel());mesh.update()
    s.render.filepath=str(folder/f'{i:04}.png');bpy.ops.render.render(write_still=True)
