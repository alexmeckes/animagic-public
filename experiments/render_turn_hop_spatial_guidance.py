"""Common frozen cameras for shape review first, then optional tracked sequence."""
from pathlib import Path
import json,sys,shutil
import numpy as np
import bpy
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_turn_hop_spatial_guidance';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
shapes='--shapes-only' in sys.argv;audit=json.loads((B/'render-audit.json').read_text())
if not shapes:
 raw=np.load(P/'candidate/deformations_vertices.npy');faces=np.load(P/'candidate/deformations_faces.npy');base=np.load(P/'baseline/deformations_vertices.npy')
lo,hi=np.asarray(audit['bounds']);center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights();s=bpy.context.scene;s.render.resolution_y=600
mat=bpy.data.materials.new('BlueClay');mat.use_nodes=True;shader=mat.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=(.14,.35,.62,1);shader.inputs['Roughness'].default_value=.65
cd=bpy.data.cameras.new('CommonCamera');cd.type='ORTHO';cd.ortho_scale=audit['ortho_scale'];cam=bpy.data.objects.new('CommonCamera',cd);s.collection.objects.link(cam);s.camera=cam
o=bpy.data.objects.new('Diagnostic',bpy.data.meshes.new('Diagnostic'));s.collection.objects.link(o);visibility={}
for view,direction in audit['views'].items():
 direction=Vector(direction).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();inverse=np.array(cam.matrix_world.inverted());visibility[view]={}
 for method in (['independent','target'] if shapes else ['tracked']):
  folder=P/f'render-{method}-{view}';folder.mkdir(exist_ok=True);bounds=[]
  for i in ([16,17,18,19] if shapes else range(31)):
   if shapes:
    a=np.load(P/('targets' if method=='target' else 'independent')/f'{i:04d}.npz');used,inv=np.unique(a['faces'],return_inverse=True);v,f=a['vertices'][used],inv.reshape(a['faces'].shape)
   else:v,f=raw[i],faces
   cv=v@inverse[:3,:3].T+inverse[:3,3];bound=float(max((abs(cv[:,0])/(cd.ortho_scale/2)).max(),(abs(cv[:,1])/(cd.ortho_scale*600/720/2)).max()));bounds.append(bound);assert bound<1,(method,view,i,'Clipped')
   dest=folder/f'{i:04d}.png'
   if not shapes and i<16 and np.array_equal(v,base[i]):shutil.copy2(B/f'render-tracked-{view}/{i:04d}.png',dest);continue
   mesh=bpy.data.meshes.new('Diagnostic');mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update();mesh.materials.append(mat)
   for poly in mesh.polygons:poly.use_smooth=True
   old=o.data;o.data=mesh;bpy.data.meshes.remove(old);s.render.filepath=str(dest);bpy.ops.render.render(write_still=True)
  visibility[view][method]=bounds
 if shapes:
  for i in range(31):
   if i not in [16,17,18,19]:shutil.copy2(B/f'render-independent-{view}/{i:04d}.png',P/f'render-independent-{view}/{i:04d}.png')
(P/('shape-render-audit.json' if shapes else 'render-audit.json')).write_text(json.dumps(dict(views=audit['views'],bounds=audit['bounds'],ortho_scale=cd.ortho_scale,candidate_screen_bound_fractions=visibility,geometry='All triangles retained; fixed cameras; no per-pose correction.',representation='Diagnostic shape priors and recovered meshes, no new rig.'),indent=2)+'\n')
