"""Render actual SkinTokens spider skin and project its joint hierarchy for review."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
P=R/'experiments/out/spider_walk';O=P/'skintokens';reset_scene();objs=import_glb(O/'raw_transfer.glb');arm=next(o for o in objs if o.type=='ARMATURE');meshes=mesh_objects(objs);assert len(meshes)==1;o=meshes[0];assert o.data.shape_keys is None
setup_world((.70,.75,.82));setup_render(900,16);s=bpy.context.scene;s.render.resolution_y=720;add_lights()
a=np.load(P/'original-mesh.npz');v=a['vertices'];center=Vector(((v.min(0)+v.max(0))/2).tolist());cd=bpy.data.cameras.new('Rig review');cd.type='ORTHO';cd.ortho_scale=1.5;cam=bpy.data.objects.new('Rig review',cd);s.collection.objects.link(cam);s.camera=cam;result={}
for name,d in [('top',(0,0,1)),('source',(.18,-1,2.4)),('opposite',(-.18,1,2.4))]:
 direction=Vector(d).normalized();cam.location=center+direction*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();s.render.filepath=str(O/f'rig-{name}.png');bpy.ops.render.render(write_still=True);points={};links=[]
 for pb in arm.pose.bones:
  q=world_to_camera_view(s,cam,arm.matrix_world@pb.head);points[pb.name]=[float(q.x)*900,(1-float(q.y))*720]
  if pb.parent:links.append([pb.parent.name,pb.name])
 result[name]=dict(points=points,links=links)
(O/'rig-projections.json').write_text(json.dumps(result,indent=2)+'\n')
