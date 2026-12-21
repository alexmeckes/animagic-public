"""Inspect isolated calibrated-leg probes before motion fitting."""
from pathlib import Path
import sys,json
import numpy as np,bpy
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
P=R/'experiments/out/spider_walk';C=P/'skintokens/calibrated';r=np.load(C/'rig_data.npz');vertical='--vertical' in sys.argv;a=np.load(C/('probes-vertical.npz' if vertical else 'probes.npz'))
reset_scene();o=mesh_objects(import_glb(P/'original-spider.glb'))[0]
# Preserve material/UV while resolving exporter vertex splitting by position.
from mathutils.kdtree import KDTree
kd=KDTree(len(r['verts_world']))
for i,p in enumerate(r['verts_world']):kd.insert(p,i)
kd.balance();index=np.array([kd.find(o.matrix_world@p.co)[1] for p in o.data.vertices]);o.parent=None;o.matrix_world.identity()
setup_world((.70,.75,.82));setup_render(600,12);s=bpy.context.scene;s.render.resolution_y=500;add_lights();center=Vector((0,0,.32));cd=bpy.data.cameras.new('Probe');cd.type='ORTHO';cd.ortho_scale=1.65;cam=bpy.data.objects.new('Probe',cd);s.collection.objects.link(cam);s.camera=cam;folder=C/('probe-vertical-render' if vertical else 'probe-render');folder.mkdir(exist_ok=True)
for view,d in [('source',(.18,-1,2.4)),('opposite',(-.18,1,2.4))]:
 direction=Vector(d).normalized();cam.location=center+direction*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
 for i,v in enumerate(a['vertices']):
  o.data.vertices.foreach_set('co',v[index].astype(np.float32).ravel());o.data.update();s.render.filepath=str(folder/f'{view}-{i:02d}.png');bpy.ops.render.render(write_still=True)
