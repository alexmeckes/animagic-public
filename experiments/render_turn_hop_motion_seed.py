"""Render the actual neural seeds and refined five-pose challenge segment."""
from pathlib import Path
import sys,json
import numpy as np,bpy
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_turn_hop_motion_seed';audit=json.loads((P/'spatial/render-audit.json').read_text())
lo,hi=np.array(audit['bounds']);center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo));frames=list(range(15,20))
arrays={n:np.load(P/n/'output/deformations_vertices.npy') for n in ['motion_seed','candidate']};f=np.load(P/'baseline/deformations_faces.npy')
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights();s=bpy.context.scene;s.render.resolution_y=600
mesh=bpy.data.meshes.new('Surface');mesh.from_pydata(arrays['candidate'][0].tolist(),[],f.tolist());mesh.update();o=bpy.data.objects.new('Surface',mesh);s.collection.objects.link(o)
mat=bpy.data.materials.new('BlueClay');mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.14,.35,.62,1);p.inputs['Roughness'].default_value=.65;mesh.materials.append(mat)
for poly in mesh.polygons:poly.use_smooth=True
cd=bpy.data.cameras.new('CommonCamera');cd.type='ORTHO';cd.ortho_scale=audit['ortho_scale'];cam=bpy.data.objects.new('CommonCamera',cd);s.collection.objects.link(cam);s.camera=cam
for view,d in audit['views'].items():
 direction=Vector(d).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
 for name,v in arrays.items():
  points=(v.reshape(-1,3)-np.array(center))@np.array(cam.rotation_euler.to_matrix())
  assert np.max(abs(points[:,0]))<cd.ortho_scale*.49 and np.max(abs(points[:,1]))<cd.ortho_scale*(600/720)*.49,'Outside frozen viewport'
  folder=P/f'render-{name}-{view}';folder.mkdir(exist_ok=False)
  for j,frame in enumerate(frames):
   mesh.vertices.foreach_set('co',v[j].ravel());mesh.update();s.render.filepath=str(folder/f'{frame:04d}.png');bpy.ops.render.render(write_still=True)
(P/'render-audit.json').write_text(json.dumps(dict(audit,frames=frames,geometry='Actual neural prediction and corrected mesh, common unchanged cameras. Five-pose segment only; no invented continuation.',representation='Dense mesh diagnostic; no rig/skin/export'),indent=2)+'\n')
