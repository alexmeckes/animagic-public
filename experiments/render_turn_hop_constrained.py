"""Three methods rendered with identical cameras; no heading or pose edits."""
from pathlib import Path
import sys,json
import numpy as np,bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_turn_hop_constrained'
arrays={n:np.load(OUT/n/'output/deformations_vertices.npy') for n in ['baseline','posthoc','constrained']}
f=np.load(OUT/'baseline/output/deformations_faces.npy')
assert all(np.array_equal(f,np.load(OUT/n/'output/deformations_faces.npy')) for n in arrays)
lo=np.stack([v.min((0,1)) for v in arrays.values()]).min(0);hi=np.stack([v.max((0,1)) for v in arrays.values()]).max(0)
center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights();s=bpy.context.scene;s.render.resolution_y=600
mesh=bpy.data.meshes.new('RecoveredSurface');mesh.from_pydata(arrays['baseline'][0].tolist(),[],f.tolist());mesh.update();o=bpy.data.objects.new('RecoveredSurface',mesh);s.collection.objects.link(o)
mat=bpy.data.materials.new('BlueClay');mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.14,.35,.62,1);p.inputs['Roughness'].default_value=.65;mesh.materials.append(mat)
for poly in mesh.polygons:poly.use_smooth=True
cd=bpy.data.cameras.new('CommonCamera');cd.type='ORTHO';cd.ortho_scale=extent*1.45;cam=bpy.data.objects.new('CommonCamera',cd);s.collection.objects.link(cam);s.camera=cam
views={'x':(1,0,.18),'minus_x':(-1,0,.18),'quarter':(1,-.45,.25)}
for view,d in views.items():
 direction=Vector(d).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
 for name,v in arrays.items():
  folder=OUT/name/f'render-{view}';folder.mkdir(exist_ok=False)
  for i in range(len(v)):
   mesh.vertices.foreach_set('co',v[i].astype(np.float32).ravel());mesh.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
(OUT/'render-audit.json').write_text(json.dumps(dict(camera_bounds=[lo.tolist(),hi.tolist()],views=views,ortho_scale=cd.ortho_scale,frames={n:len(v) for n,v in arrays.items()},fps=6,representation='Direct dense mesh arrays; no bones, target transfer, recentering or heading correction'),indent=2)+'\n')
