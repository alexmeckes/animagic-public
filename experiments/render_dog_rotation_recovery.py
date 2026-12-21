"""Render actual recovered controls using the same initial registration."""
from pathlib import Path
import json,sys
import bpy,numpy as np
from mathutils import Vector
ROOT=Path('/path/to/animagic');sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_actionmesh_rotation_control';names=['articulation','rotation','combined','factorized-oracle']
rest=np.load(OUT/'truth.npz')['rest'];center=rest.mean(0)
sequences={n:np.load(OUT/n/'aligned-recovery.npz')['vertices'] for n in names}
for n,v in sequences.items():sequences[n]=v-v.mean(1)[:,None]+center
allv=np.concatenate(list(sequences.values()));lo=np.minimum(allv.min((0,1)),rest.min(0));hi=np.maximum(allv.max((0,1)),rest.max(0));camera_center=Vector(((lo+hi)/2).tolist());extent=float(max(hi-lo))
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);s=bpy.context.scene;s.render.resolution_y=600;add_lights()
cd=bpy.data.cameras.new('Review');cd.type='ORTHO';cd.ortho_scale=extent*1.35;cam=bpy.data.objects.new('Review',cd);s.collection.objects.link(cam);s.camera=cam
mat=bpy.data.materials.new('Recovered blue clay');mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.14,.35,.62,1);p.inputs['Roughness'].default_value=.65
for name,v in sequences.items():
 f=np.load(OUT/name/'aligned-recovery.npz')['faces'];mesh=bpy.data.meshes.new(name);mesh.from_pydata(v[0].tolist(),[],f.tolist());mesh.update();o=bpy.data.objects.new(name,mesh);s.collection.objects.link(o);mesh.materials.append(mat)
 for poly in mesh.polygons:poly.use_smooth=True
 for view,direction in [('side',(1,0,.18)),('opposite',(-1,0,.18))]:
  d=Vector(direction).normalized();cam.location=camera_center+d*extent*4;cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler();folder=OUT/name/f'recovery-{view}';folder.mkdir(exist_ok=False)
  for i,points in enumerate(v):
   mesh.vertices.foreach_set('co',points.astype(np.float32).ravel());mesh.update();s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
 bpy.data.objects.remove(o,do_unlink=True)
(OUT/'recovery-render.json').write_text(json.dumps(dict(frames_per_case=31,fps=6,views=['side','opposite'],representation='Native ActionMesh surfaces, no skeleton or original-mesh transfer',transform='One initial similarity shared across cases; per-frame centroid centered for display only. No pose, shape, temporal or rotation repair.',camera_scale=cd.ortho_scale,camera_center=list(camera_center)),indent=2)+'\n')
