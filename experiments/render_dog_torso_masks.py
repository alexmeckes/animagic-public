"""Occlusion-aware approximate torso semantic masks aligned with saved template bank."""
from pathlib import Path
import sys,json,math
import bpy,numpy as np
from mathutils import Matrix,Vector
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
SOURCE=ROOT/'experiments/out/dog_actionmesh_turn_hop';OUT=ROOT/'experiments/out/dog_torso_heading';BANK=ROOT/'experiments/out/dog_actionmesh_heading_tracker/fine'
folder=OUT/'torso-masks';folder.mkdir(exist_ok=False)
reset_scene();setup_world((.63,.68,.75));setup_render(384,16);s=bpy.context.scene;s.render.resolution_y=384;s.render.film_transparent=True;s.render.image_settings.color_mode='RGBA';add_lights()
objs=import_glb(SOURCE/'original-generated.glb');o=mesh_objects(objs)[0]
pre=json.loads((SOURCE/'model-preflight.json').read_text())['original_to_normalized'];C=np.eye(4);C[:3,:3]*=pre['scale'];C[:3,3]=-np.array(pre['subtract_translation'])*pre['scale'];o.matrix_world=Matrix(C.tolist())@o.matrix_world
M=o.matrix_world.copy();o.parent=None;o.matrix_world=M;o.modifiers.clear()
for x in objs:
 if x!=o and x.name in bpy.data.objects:bpy.data.objects.remove(x,do_unlink=True)
world=np.array([M@p.co for p in o.data.vertices]);center=(world.min(0)+world.max(0))/2
extent=float(np.linalg.norm(np.ptp(world,axis=0)));inverse=np.array(M.inverted())
rig=np.load(SOURCE/'skeletal/rig_data.npz');kd=KDTree(len(rig['verts_world']))
for i,p in enumerate(rig['verts_world']):kd.insert(Vector(p),i)
kd.balance();matches=[kd.find(Vector(p)) for p in world];dist=max(m[2] for m in matches);assert dist<1e-5,dist
weights=rig['weights'][[m[1] for m in matches],:3].sum(1)
o.data.materials.clear()
for label,col in [('Excluded',(0,0,0,1)),('Torso',(1,1,1,1))]:
 mat=bpy.data.materials.new(label);mat.use_nodes=True;nodes=mat.node_tree.nodes;nodes.clear();em=nodes.new('ShaderNodeEmission');em.inputs['Color'].default_value=col;out=nodes.new('ShaderNodeOutputMaterial');mat.node_tree.links.new(em.outputs[0],out.inputs['Surface']);o.data.materials.append(mat)
selected=[]
for poly in o.data.polygons:
 poly.material_index=int(weights[list(poly.vertices)].mean()>.6)
 if poly.material_index:selected.append(poly.index)
cd=bpy.data.cameras.new('FixedTemplateCamera');cd.type='ORTHO';cd.ortho_scale=extent*1.15;cam=bpy.data.objects.new('FixedTemplateCamera',cd);s.collection.objects.link(cam);s.camera=cam
for b in json.loads((BANK/'manifest.json').read_text()):
 e=math.radians(b['elevation_degrees']);back=Vector((math.cos(e),0,math.sin(e)));cam.location=Vector(center)+back*extent*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler()
 a=math.radians(b['yaw_degrees']);R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
 p=(world-center)@R.T+center;local=p@inverse[:3,:3].T+inverse[:3,3];o.data.vertices.foreach_set('co',local.astype(np.float32).ravel());o.data.update();s.render.filepath=str(folder/b['file']);bpy.ops.render.render(write_still=True)
(OUT/'region.json').write_text(json.dumps(dict(torso_bones=json.loads(str(rig['bone_names']))[:3],face_indices=selected,selected_faces=len(selected),total_faces=len(o.data.polygons),max_rig_mapping_distance=dist,policy='Mean pelvis/spine/chest weight >0.6; black excluded geometry remains an occluder. Approximate region, not anatomical truth.'),indent=2)+'\n')
