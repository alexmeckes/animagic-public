"""Independent spatial shapes versus fixed-topology recovery under common cameras."""
from pathlib import Path
import sys,json
import numpy as np,bpy
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_turn_hop_latent_shapes'
raw=np.load(P/'baseline/deformations_vertices.npy');faces=np.load(P/'baseline/deformations_faces.npy')
def surface(i):
 a=dict(np.load(P/f'independent/{i:04d}.npz'));used,inv=np.unique(a['faces'],return_inverse=True)
 # Flash extraction includes unused grid vertices. Preserve every triangle.
 return dict(vertices=a['vertices'][used],faces=inv.reshape(a['faces'].shape))
ind=[surface(i) for i in range(31)]
lo=np.stack([raw.min((0,1)),*[a['vertices'].min(0) for a in ind]]).min(0);hi=np.stack([raw.max((0,1)),*[a['vertices'].max(0) for a in ind]]).max(0)
center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights();s=bpy.context.scene;s.render.resolution_y=600
mat=bpy.data.materials.new('BlueClay');mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.14,.35,.62,1);p.inputs['Roughness'].default_value=.65
cd=bpy.data.cameras.new('CommonCamera');cd.type='ORTHO';cd.ortho_scale=extent*1.45;cam=bpy.data.objects.new('CommonCamera',cd);s.collection.objects.link(cam);s.camera=cam
mesh=bpy.data.meshes.new('Diagnostic');o=bpy.data.objects.new('Diagnostic',mesh);s.collection.objects.link(o)
views={'x':(1,0,.18),'minus_x':(-1,0,.18),'quarter':(1,-.45,.25)}
for view,d in views.items():
 direction=Vector(d).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
 for name in ['raw','independent']:
  folder=P/f'render-{name}-{view}';folder.mkdir(exist_ok=False)
  for i in range(31):
   v,f=(raw[i],faces) if name=='raw' else (ind[i]['vertices'],ind[i]['faces'])
   old=o.data;mesh=bpy.data.meshes.new('Diagnostic');mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update();mesh.materials.append(mat)
   for poly in mesh.polygons:poly.use_smooth=True
   o.data=mesh;bpy.data.meshes.remove(old)
   s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
(P/'render-audit.json').write_text(json.dumps(dict(frames=31,fps=6,views=views,bounds=[lo.tolist(),hi.tolist()],ortho_scale=cd.ortho_scale,geometry='All original triangles; unused grid vertices omitted, no decimation, floaters removal, alignment, frame-dependent transform or smoothing',representation='Left recovery shares topology; independent shapes have changing topology, no rig'),indent=2)+'\n')
