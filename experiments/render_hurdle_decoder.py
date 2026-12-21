"""Paired raw surface comparison with identical fixed cameras and lighting."""
from pathlib import Path
import sys,json
import numpy as np
import bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_decoder'
arrays={n:np.load(OUT/n/'output/deformations_vertices.npy') for n in ['default','overlap']}
faces={n:np.load(OUT/n/'output/deformations_faces.npy') for n in arrays}
assert np.array_equal(faces['default'],faces['overlap'])
assert np.array_equal(arrays['default'][0],arrays['overlap'][0])
lo=np.stack([v.min((0,1)) for v in arrays.values()]).min(0);hi=np.stack([v.max((0,1)) for v in arrays.values()]).max(0)
center=Vector(((lo+hi)/2).tolist());extent=float(np.max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);add_lights()
s=bpy.context.scene;s.render.resolution_y=600
mesh=bpy.data.meshes.new('raw');mesh.from_pydata(arrays['default'][0].tolist(),[],faces['default'].tolist());mesh.update()
obj=bpy.data.objects.new('Raw surface',mesh);s.collection.objects.link(obj)
mat=bpy.data.materials.new('Blue');mat.use_nodes=True;mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.14,.35,.62,1);mat.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.65;mesh.materials.append(mat)
for face in mesh.polygons:face.use_smooth=True
cd=bpy.data.cameras.new('Paired fixed camera');cd.type='ORTHO';cd.ortho_scale=extent*1.45
cam=bpy.data.objects.new('Camera',cd);s.collection.objects.link(cam);s.camera=cam
views={'x':(1,0,.18),'minus_x':(-1,0,.18),'quarter':(1,-.45,.25)}
for view,d in views.items():
 direction=Vector(d).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
 for name,v in arrays.items():
  folder=OUT/name/f'render-{view}';folder.mkdir(exist_ok=False)
  for i in range(31):
   mesh.vertices.foreach_set('co',v[i].astype(np.float32).ravel());mesh.update();s.render.filepath=str(folder/f'{i:04}.png');bpy.ops.render.render(write_still=True)
(OUT/'render-audit.json').write_text(json.dumps(dict(camera_bounds=[lo.tolist(),hi.tolist()],views=views,orthographic_scale=cd.ortho_scale,frames=31,fps=6,geometry='Unchanged raw arrays, common camera/light/material; no skinning, smoothing or registration'),indent=2)+'\n')
