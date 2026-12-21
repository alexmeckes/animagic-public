"""Reimport actual skeletal GLB, verify sampled parity, render it and its joint overlay."""
from pathlib import Path
import os
import sys,json,struct
import bpy,numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from bpy_extras.object_utils import world_to_camera_view
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(R/'experiments/out/spider_walk')));O=P/'delivery';O.mkdir(exist_ok=True);reference=np.load(P/'fit/reference120.npy');reset_scene();bpy.context.scene.render.fps=60;objs=import_glb(P/'spider-walk.glb');arm=next(o for o in objs if o.type=='ARMATURE');o=mesh_objects(objs)[0];assert o.data.shape_keys is None and any(m.type=='ARMATURE' for m in o.modifiers);s=bpy.context.scene;s.render.fps=60
blob=(P/'spider-walk.glb').read_bytes();n=struct.unpack_from('<I',blob,12)[0];meta=json.loads(blob[20:20+n]);assert len(meta['skins'])==1 and len(meta['animations'])==1 and not any('targets' in p for m in meta['meshes'] for p in m['primitives'])
def coords():
 ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh();v=np.array([ev.matrix_world@p.co for p in me.vertices]);ev.to_mesh_clear();return v
s.frame_set(0);kd=KDTree(len(reference[0]))
for i,p in enumerate(reference[0]):kd.insert(p,i)
kd.balance();ix=np.array([kd.find(p)[1] for p in coords()]);errors=[]
for i in range(len(reference)):s.frame_set(i//2,subframe=(i%2)/2);errors.append(float(np.linalg.norm(coords()-reference[i,ix],axis=1).max()))
assert max(errors)<1e-4,max(errors)
(O/'roundtrip.json').write_text(json.dumps(dict(passed=True,sample_fps=120,samples=len(reference),max_vertex_error=max(errors),bones=len(meta['skins'][0]['joints']),skins=1,animations=1,morphs=0,duration=(len(reference)-1)/120,meaning='Actual GLB reimport, native poses and between-key samples. Not contact/loop acceptance.'),indent=2)+'\n')
setup_world((.70,.75,.82));setup_render(720,12);s.render.resolution_y=600;add_lights();center=Vector(((reference.min((0,1))+reference.max((0,1)))/2).tolist());cd=bpy.data.cameras.new('Playback');cd.type='ORTHO';cd.ortho_scale=max(1.6,float(np.linalg.norm(reference.max((0,1))-reference.min((0,1))))*1.35)
if os.environ.get('ANIMAGIC_SPIDER_REVIEW_CAMERA'):
 record=json.loads(Path(os.environ['ANIMAGIC_SPIDER_REVIEW_CAMERA']).read_text());center=Vector(record['camera_center']);cd.ortho_scale=record['ortho_scale']
cam=bpy.data.objects.new('Playback',cd);s.collection.objects.link(cam);s.camera=cam;projections={};allcoords=[];bounds={}
for view,d in [('front',(.18,-1,2.4)),('back',(-.18,1,2.4))]:
 direction=Vector(d).normalized();cam.location=center+direction*4;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler();folder=O/f'render-{view}';folder.mkdir(exist_ok=True);projections[view]=[];bounds[view]=[]
 for i in range(round((len(reference)-1)/120*24)+1):
  frame=i*60/24;s.frame_set(int(frame),subframe=frame-int(frame));bpy.context.view_layer.update();points=coords();cv=np.array(cam.matrix_world.inverted());camv=points@cv[:3,:3].T+cv[:3,3];bound=float(max(abs(camv[:,0]).max()/(cd.ortho_scale/2),abs(camv[:,1]).max()/(cd.ortho_scale*600/720/2)));bounds[view].append(bound);assert bound<1,'Clipped actual export'
  if view=='front':allcoords.append(points)
  s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True);links=[]
  for pb in arm.pose.bones:
   if not pb.parent:continue
   pair=[]
   for p in [pb.parent.head,pb.head]:
    q=world_to_camera_view(s,cam,arm.matrix_world@p);pair.append([float(q.x)*720,(1-float(q.y))*600])
   links.append(pair)
  projections[view].append(links)
np.save(O/'actual24.npy',np.array(allcoords,dtype=np.float32));(O/'skeleton-projections.json').write_text(json.dumps(projections)+'\n');(O/'render-audit.json').write_text(json.dumps(dict(representation='Actual reimported GLB driven by its43 animated bones. Original textured surface, zero morph targets.',fps=24,frames=round((len(reference)-1)/120*24)+1,camera_center=list(center),ortho_scale=cd.ortho_scale,screen_bound_fractions=bounds),indent=2)+'\n')
print('Actual export playback rendered, max roundtrip error',max(errors))
