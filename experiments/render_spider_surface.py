"""Original-material dense/fit surface diagnostic, explicitly not exported rig playback."""
from pathlib import Path
import os
import sys,json
import bpy,numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')));stage=sys.argv[sys.argv.index('--')+1];O=P/stage;a=np.load(O/('candidate.npz' if stage=='dense' else 'evaluated.npz'));v=a['vertices'];frames=a['frames'] if 'frames' in a else np.arange(len(v))
matched='--matched' in sys.argv
if matched:
 O=P/'delivery/dense-matched';O.mkdir(exist_ok=True);camera_record=json.loads((P/'delivery/render-audit.json').read_text())
reset_scene();o=mesh_objects(import_glb(P/'original-spider.glb'))[0];kd=KDTree(len(v[0]))
for i,p in enumerate(v[0]):kd.insert(p,i)
kd.balance();index=np.array([kd.find(o.matrix_world@p.co)[1] for p in o.data.vertices]);o.parent=None;o.matrix_world.identity();setup_world((.70,.75,.82));setup_render(720,12);s=bpy.context.scene;s.render.resolution_y=600;s.render.fps=6;add_lights();center=Vector(((v.min((0,1))+v.max((0,1)))/2).tolist());cd=bpy.data.cameras.new('Shared review');cd.type='ORTHO';cd.ortho_scale=max(1.5,float(np.linalg.norm(v.max((0,1))-v.min((0,1))))*1.35);cam=bpy.data.objects.new('Shared review',cd);s.collection.objects.link(cam);s.camera=cam
if matched:center=Vector(camera_record['camera_center']);cd.ortho_scale=camera_record['ortho_scale']
for view,d in [('front',(.18,-1,2.4)),('back',(-.18,1,2.4))]:
 direction=Vector(d).normalized();cam.location=center+direction*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();folder=O/f'render-{view}';folder.mkdir(exist_ok=True)
 for j,points in enumerate(v):
  if matched and int(frames[j]) not in [0,8,13,20,25,30]:continue
  o.data.vertices.foreach_set('co',points[index].astype(np.float32).ravel());o.data.update();s.render.filepath=str(folder/f'{int(frames[j]):04d}.png');bpy.ops.render.render(write_still=True)
(O/'render-audit.json').write_text(json.dumps(dict(frames=frames.tolist(),views=['front','back'],representation='Original-material evaluated surface diagnostic; not actual exported armature playback.',ortho_scale=cd.ortho_scale,center=list(center)),indent=2)+'\n')
