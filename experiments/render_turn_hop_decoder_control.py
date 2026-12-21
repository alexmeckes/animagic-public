"""All raw control surfaces under the previously frozen cameras."""
from pathlib import Path
import json,sys
import numpy as np
import bpy
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_turn_hop_decoder_control';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
a=json.loads((B/'render-audit.json').read_text());lo,hi=np.asarray(a['bounds']);center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights();s=bpy.context.scene;s.render.resolution_y=600
mat=bpy.data.materials.new('BlueClay');mat.use_nodes=True;shader=mat.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=(.14,.35,.62,1);shader.inputs['Roughness'].default_value=.65
cd=bpy.data.cameras.new('CommonCamera');cd.type='ORTHO';cd.ortho_scale=a['ortho_scale'];cam=bpy.data.objects.new('CommonCamera',cd);s.collection.objects.link(cam);s.camera=cam
o=bpy.data.objects.new('Diagnostic',bpy.data.meshes.new('Diagnostic'));s.collection.objects.link(o);visibility={}
# One enlarged, shared extraction camera scale includes the raw DMC domain box.
extraction_scale=a['ortho_scale']*1.8
for view,direction in a['views'].items():
 direction=Vector(direction).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();inverse=np.array(cam.matrix_world.inverted());visibility[view]={}
 folder=P/f'render-{view}';folder.mkdir(exist_ok=True)
 for path in sorted((P/'meshes').glob('*.npz')):
  cd.ortho_scale=extraction_scale if path.stem.startswith(('adaptive127','dense127','uniform127')) else a['ortho_scale']
  data=np.load(path);used,inv=np.unique(data['faces'],return_inverse=True);v,f=data['vertices'][used],inv.reshape(data['faces'].shape)
  cv=v@inverse[:3,:3].T+inverse[:3,3];bound=float(max((abs(cv[:,0])/(cd.ortho_scale/2)).max(),(abs(cv[:,1])/(cd.ortho_scale*600/720/2)).max()));visibility[view][path.stem]=bound;assert bound<1,(view,path.stem,'Clipped')
  mesh=bpy.data.meshes.new('Diagnostic');mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update();mesh.materials.append(mat)
  for poly in mesh.polygons:poly.use_smooth=True
  old=o.data;o.data=mesh;bpy.data.meshes.remove(old);s.render.filepath=str(folder/(path.stem+'.png'));bpy.ops.render.render(write_still=True)
(P/'render-audit.json').write_text(json.dumps(dict(views=a['views'],bounds=a['bounds'],ortho_scales={'precision':a['ortho_scale'],'extraction':extraction_scale},screen_bound_fractions=visibility,representation='Independent raw shapes, no rig or tracked motion; all triangles retained.'),indent=2)+'\n')
