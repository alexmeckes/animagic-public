"""Reimport the actual exported skeleton; render source camera and opposite view."""
from pathlib import Path
import sys,json,hashlib
import bpy,numpy as np
from mathutils import Matrix,Vector
from mathutils.kdtree import KDTree
from bpy_extras.object_utils import world_to_camera_view
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_turn_hop_structure'
if '--orientation' in sys.argv:P=P/'orientation'
reset_scene()
# The importer converts seconds to scene frames at import time.
s=bpy.context.scene;s.render.fps=60;s.render.fps_base=1
bpy.ops.import_scene.gltf(filepath=str(P/'dog-turn-hop-structure.glb'))
arm=next(o for o in s.objects if o.type=='ARMATURE');obj=next(o for o in s.objects if o.type=='MESH');assert obj.data.shape_keys is None
setup_world((.24,.29,.36));setup_render(1156,16);s.render.resolution_y=917;add_lights()
caminfo=json.loads((P/'camera.json').read_text());reg=json.loads((P/'registration.json').read_text());sc=reg['scale'];off=np.array(reg['offset']);mat=np.array(caminfo['matrix']);right=mat[0];up=-mat[1];back=np.cross(right,up)
center=(np.array([578,458.5])-caminfo['shift'])/caminfo['scale'];center=(center@mat-off)/sc
cd=bpy.data.cameras.new('Fixed estimated source camera');cd.type='ORTHO';cd.ortho_scale=1156/caminfo['scale']/sc;cam=bpy.data.objects.new('Fixed estimated source camera',cd);s.collection.objects.link(cam);s.camera=cam
ref=np.load(P/'export-reference60.npy');expected=np.load(P/'evaluated.npz')['vertices'];s.frame_set(0);dg=bpy.context.evaluated_depsgraph_get();ev=obj.evaluated_get(dg);me=ev.to_mesh();first=np.array([ev.matrix_world@v.co for v in me.vertices]);ev.to_mesh_clear()
tree=KDTree(len(ref[0]))
for i,p in enumerate(ref[0]):tree.insert(p,i)
tree.balance();matches=[tree.find(p) for p in first];index=np.array([x[1] for x in matches]);assert max(x[2] for x in matches)<1e-4
errors=[];bone_lengths=[]
for j in range(41):
 s.frame_set(j);ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh();pts=np.array([ev.matrix_world@v.co for v in me.vertices]);ev.to_mesh_clear();errors.append(float(np.linalg.norm(pts-ref[j,index],axis=1).max()));bone_lengths.append([float((pb.tail-pb.head).length) for pb in arm.pose.bones])
projections={};render_bounds={}
for view in ['source','opposite','quarter']:
 if view=='source':rr,uu,bb=right,up,back;cc=center;cd.ortho_scale=1156/caminfo['scale']/sc
 else:
  bb=np.array([-1.,0.,.18]) if view=='opposite' else np.array([1.,-.45,.25]);bb/=np.linalg.norm(bb);rr=np.cross([0,0,1],bb);rr/=np.linalg.norm(rr);uu=np.cross(bb,rr);cc=(expected.min((0,1))+expected.max((0,1)))/2;cd.ortho_scale=float(np.ptp(expected.reshape(-1,3),axis=0).max()*1.4)
 m=np.eye(4);m[:3,:3]=np.stack([rr,uu,bb],1);m[:3,3]=cc+bb*5;cam.matrix_world=Matrix(m.tolist());folder=P/f'render-{view}';folder.mkdir(exist_ok=False);projections[view]={}
 for i in range(5):
  s.frame_set(i*10);dg=bpy.context.evaluated_depsgraph_get();dg.update();rows=[]
  for pb in arm.pose.bones:
   points=[]
   for p in [pb.head,pb.tail]:
    xy=world_to_camera_view(s,cam,arm.matrix_world@p);points.append([float(xy.x)*1156,(1-float(xy.y))*917])
   rows.append(dict(name=pb.name,parent=pb.parent.name if pb.parent else None,endpoints=points))
  projections[view][str(i+15)]=rows;s.render.filepath=str(folder/f'{i+15:04d}.png');bpy.ops.render.render(write_still=True)
(P/'skeleton-projections.json').write_text(json.dumps(projections)+'\n')
(P/'roundtrip.json').write_text(json.dumps(dict(asset_sha256=hashlib.sha256((P/'dog-turn-hop-structure.glb').read_bytes()).hexdigest(),maximum_skin_error=max(errors),errors=errors,sample_times=(np.arange(41)/60).tolist(),samples=41,native_error_max=max(errors[::10]),bone_length_max_variation=float(np.ptp(np.array(bone_lengths),axis=0).max()),joints=len(arm.pose.bones),morph_targets=0,method='Actual GLB reimport; skin evaluation at60fps including native keys and intervening times, rendered native poses in three fixed views. No target-engine qualification.',passed=max(errors)<1e-4),indent=2)+'\n')
print('ROUNDTRIP_MAX',max(errors),flush=True)
