"""Paired-shape preflight or candidate AI shapes under fixed shared cameras."""
from pathlib import Path
import json,sys
import numpy as np
import bpy
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_predictor_adapter';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
pre='--preflight' in sys.argv;pr=json.loads((P/'protocol.json').read_text());truth=np.load(P/'input/truth.npz')
if pre:
 lo,hi=truth['vertices'].min((0,1)),truth['vertices'].max((0,1));scale=float(max(hi-lo))*1.55;views={'x':[1,0,.18],'minus_x':[-1,0,.18],'quarter':[1,-.65,.35]};frames=pr['preflight_frames'];methods=['truth','preflight']
else:
 a=json.loads((B/'render-audit.json').read_text());lo,hi=np.asarray(a['bounds']);scale=a['ortho_scale'];views=a['views'];frames=pr['ai_new_frames'];methods=['candidate']
center=Vector(((lo+hi)/2).tolist());extent=float(max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights();s=bpy.context.scene;s.render.resolution_y=600
mat=bpy.data.materials.new('BlueClay');mat.use_nodes=True;shader=mat.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=(.14,.35,.62,1);shader.inputs['Roughness'].default_value=.65
cd=bpy.data.cameras.new('CommonCamera');cd.type='ORTHO';cd.ortho_scale=scale;cam=bpy.data.objects.new('CommonCamera',cd);s.collection.objects.link(cam);s.camera=cam
o=bpy.data.objects.new('Diagnostic',bpy.data.meshes.new('Diagnostic'));s.collection.objects.link(o);visibility={}
for view,direction in views.items():
 direction=Vector(direction).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();inverse=np.array(cam.matrix_world.inverted());visibility[view]={}
 for method in methods:
  folder=P/f'render-{method}-{view}';folder.mkdir(exist_ok=True)
  for i in frames:
   if method=='truth':v,f=truth['vertices'][i],truth['faces']
   else:
    a=np.load(P/method/f'{i:04d}.npz');used,inv=np.unique(a['faces'],return_inverse=True);v,f=a['vertices'][used],inv.reshape(a['faces'].shape)
   cv=v@inverse[:3,:3].T+inverse[:3,3];bound=float(max((abs(cv[:,0])/(scale/2)).max(),(abs(cv[:,1])/(scale*600/720/2)).max()));visibility[view][f'{method}-{i}']=bound;assert bound<1,(view,method,i,'Clipped')
   mesh=bpy.data.meshes.new('Diagnostic');mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update();mesh.materials.append(mat)
   for poly in mesh.polygons:poly.use_smooth=True
   old=o.data;o.data=mesh;bpy.data.meshes.remove(old);s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
(P/('preflight-render-audit.json' if pre else 'render-audit.json')).write_text(json.dumps(dict(views=views,bounds=[lo.tolist(),hi.tolist()],ortho_scale=scale,screen_bound_fractions=visibility,representation='All returned triangles retained. Static diagnostics, no new rig.'),indent=2)+'\n')
