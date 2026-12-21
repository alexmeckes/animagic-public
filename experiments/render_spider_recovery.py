"""Raw spider recovery review with all faces, shared framing and opposite views."""
from pathlib import Path
import os
import sys,json
import bpy,numpy as np
from mathutils import Vector
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')))/'recovery';aligned='--aligned' in sys.argv
if aligned:
 a=np.load(P/'aligned.npz');v,f=a['vertices'],a['faces']
else:v=np.load(P/'output/deformations_vertices.npy');f=np.load(P/'output/deformations_faces.npy')
reset_scene();setup_world((.68,.73,.79));setup_render(720,12);s=bpy.context.scene;s.render.resolution_y=600;s.render.fps=6;add_lights()
me=bpy.data.meshes.new('Raw recovered surface');me.from_pydata(v[0].tolist(),[],f.tolist());me.update();o=bpy.data.objects.new('ActionMesh raw spider - NOT skeletal',me);s.collection.objects.link(o)
m=bpy.data.materials.new('Blue clay');m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.11,.31,.56,1);bs.inputs['Roughness'].default_value=.7;me.materials.append(m)
lo,hi=v.min((0,1)),v.max((0,1));center=Vector(((lo+hi)/2).tolist());extent=float(max(hi-lo));cd=bpy.data.cameras.new('Review');cd.type='ORTHO';cd.ortho_scale=extent*1.55;cam=bpy.data.objects.new('Review',cd);s.collection.objects.link(cam);s.camera=cam
preview='--preview' in sys.argv
views={'front':(.18,-1,2.4),'back':(-.18,1,2.4),'side':(1,0,.7),'top':(0,0,1)} if preview else {'front':(.18,-1,2.4),'back':(-.18,1,2.4)}
for name,d in views.items():
 direction=Vector(d).normalized();cam.location=center+direction*extent*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();folder=P/(('aligned-' if aligned else '')+('orientation' if preview else f'render-{name}'));folder.mkdir(exist_ok=True)
 for i in ([0,10,20,30] if preview else range(len(v))):
  me.vertices.foreach_set('co',v[i].astype(np.float32).ravel());me.update();s.render.filepath=str(folder/(f'{name}-{i:04d}.png' if preview else f'{i:04d}.png'));bpy.ops.render.render(write_still=True)
(P/(('aligned-' if aligned else '')+('orientation-audit.json' if preview else 'render-audit.json'))).write_text(json.dumps(dict(bounds=[lo.tolist(),hi.tolist()],ortho_scale=cd.ortho_scale,center=list(center),views=views,vertices=len(v[0]),triangles=len(f),frames=len(v),fps=6,representation='Raw ActionMesh fixed topology; no rig, smoothing or filtering'),indent=2)+'\n')
