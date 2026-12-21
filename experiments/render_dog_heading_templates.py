"""Render original static model template bank. No motion or camera truth inputs."""
from pathlib import Path
import sys,json,math
import bpy,numpy as np
from mathutils import Matrix,Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
SOURCE=ROOT/'experiments/out/dog_actionmesh_turn_hop';OUT=ROOT/'experiments/out/dog_actionmesh_heading_tracker'
mode=sys.argv[sys.argv.index('--')+1];assert mode in ['coarse','fine']
protocol=json.loads((OUT/'protocol.json').read_text());stage=protocol[mode]
elevations=stage.get('elevations_degrees') or [json.loads((OUT/'calibration.json').read_text())['best']['elevation_degrees']]
folder=OUT/mode;folder.mkdir(exist_ok=False)
reset_scene();setup_world((.63,.68,.75));setup_render(384,16);s=bpy.context.scene;s.render.resolution_y=384;s.render.film_transparent=True;s.render.image_settings.color_mode='RGBA';add_lights()
objs=import_glb(SOURCE/'original-generated.glb');o=mesh_objects(objs)[0]
pre=json.loads((SOURCE/'model-preflight.json').read_text())['original_to_normalized'];C=np.eye(4);C[:3,:3]*=pre['scale'];C[:3,3]=-np.array(pre['subtract_translation'])*pre['scale'];o.matrix_world=Matrix(C.tolist())@o.matrix_world
M=o.matrix_world.copy();o.parent=None;o.matrix_world=M;o.modifiers.clear()
for x in objs:
 if x!=o and x.name in bpy.data.objects:bpy.data.objects.remove(x,do_unlink=True)
world=np.array([M@p.co for p in o.data.vertices]);center=(world.min(0)+world.max(0))/2
extent=float(np.linalg.norm(np.ptp(world,axis=0)));inverse=np.array(M.inverted())
cd=bpy.data.cameras.new('EstimatedFixedCamera');cd.type='ORTHO';cd.ortho_scale=extent*1.15;cam=bpy.data.objects.new('EstimatedFixedCamera',cd);s.collection.objects.link(cam);s.camera=cam
manifest=[]
for elevation in elevations:
 e=math.radians(elevation);back=Vector((math.cos(e),0,math.sin(e)));cam.location=Vector(center)+back*extent*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler()
 for yaw in stage['yaw_degrees']:
  a=math.radians(yaw);R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
  p=(world-center)@R.T+center;local=p@inverse[:3,:3].T+inverse[:3,3];o.data.vertices.foreach_set('co',local.astype(np.float32).ravel());o.data.update()
  name=f'{len(manifest):04d}.png';s.render.filepath=str(folder/name);bpy.ops.render.render(write_still=True)
  manifest.append(dict(file=name,yaw_degrees=yaw,elevation_degrees=elevation))
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(f'Rendered {len(manifest)} {mode} templates from original model only',flush=True)
