"""Render unchanged baseline and heading candidate, both opposing views."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_actionmesh_heading_tracker';CONTROL=ROOT/'experiments/out/dog_actionmesh_rotation_control'
source=np.load(ROOT/'experiments/out/dog_actionmesh_turn_hop/original-mesh.npz')['vertices'];center=source.mean(0)
baseline=np.load(CONTROL/'combined/aligned-recovery.npz');candidate=np.load(OUT/'candidate.npz')
seq={n:d['vertices']-d['vertices'].mean(1)[:,None]+center for n,d in [('baseline',baseline),('candidate',candidate)]}
points=np.concatenate(list(seq.values()));lo=points.min((0,1));hi=points.max((0,1));cc=(lo+hi)/2;extent=float(max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(600,16);s=bpy.context.scene;s.render.resolution_y=540;s.render.film_transparent=True;s.render.image_settings.color_mode='RGBA';add_lights()
cd=bpy.data.cameras.new('Review');cd.type='ORTHO';cd.ortho_scale=extent*1.3;cam=bpy.data.objects.new('Review',cd);s.collection.objects.link(cam);s.camera=cam
mat=bpy.data.materials.new('Recovered surface');mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.14,.35,.62,1);p.inputs['Roughness'].default_value=.65
for name,vs in seq.items():
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(vs[0].tolist(),[],candidate['faces'].tolist());mesh.materials.append(mat);mesh.update();o=bpy.data.objects.new(name,mesh);s.collection.objects.link(o)
 for poly in mesh.polygons:poly.use_smooth=True
 for view,direction in [('side',(1,0,.18)),('opposite',(-1,0,.18))]:
  back=Vector(direction).normalized();cam.location=Vector(cc)+back*extent*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler();folder=OUT/f'{name}-{view}';folder.mkdir(exist_ok=False)
  for i,v in enumerate(vs):
   mesh.vertices.foreach_set('co',v.astype(np.float32).ravel());mesh.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
 bpy.data.objects.remove(o,do_unlink=True)
(OUT/'render.json').write_text(json.dumps(dict(representation='Actual ActionMesh surface plus global rotation; no skeleton, no new skinning',views=['side','opposite'],display_transform='Per-frame centroid centered only; common camera and scale for both recoveries',camera_center=cc.tolist(),ortho_scale=cd.ortho_scale,frames=31,fps=6),indent=2)+'\n')
