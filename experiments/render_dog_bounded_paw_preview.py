"""24fps presentation of the actual skeletal GLB and linearly sampled dense reference."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,bpy
from mathutils import Vector,Matrix
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights,import_glb
BASE=ROOT/'experiments/out/dog_actionmesh_jump';FIT=BASE/'articulated_paws/fit';OUT=FIT/'preview24';OUT.mkdir(exist_ok=True);v=np.load(FIT/'evaluated.npz')['target'];expected=np.load(FIT/'export-reference.npy');nativefps=float(np.load(FIT/'motion.npz')['fps']);assert nativefps==6
reset_scene();setup_world((.63,.68,.75));setup_render(720,16);s=bpy.context.scene;s.render.resolution_y=600;s.render.fps=24;s.render.fps_base=1;add_lights();objs=import_glb(FIT/'dog-skintokens-jump.glb');o=next(o for o in objs if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers));s.frame_set(0)
kd=KDTree(len(expected[0]))
for i,p in enumerate(expected[0]):kd.insert(p,i)
kd.balance();rest=np.array([o.matrix_world@p.co for p in o.data.vertices]);matches=[kd.find(p) for p in rest];assert max(p[2] for p in matches)<1e-5;ix=np.array([p[1] for p in matches])
dense=o.copy();dense.data=o.data.copy();dense.parent=None;dense.matrix_world=Matrix.Identity(4);dense.modifiers.clear();s.collection.objects.link(dense);dense.name='Dense reference'
lo=np.minimum(v.min((0,1)),expected.min((0,1)));hi=np.maximum(v.max((0,1)),expected.max((0,1)));review_camera=json.loads((BASE/'preview24/preview-review.json').read_text());center=Vector(review_camera['camera_center']);cd=bpy.data.cameras.new('Review');cd.type='ORTHO';cd.ortho_scale=review_camera['camera_scale'];cam=bpy.data.objects.new('Review',cd);s.collection.objects.link(cam);s.camera=cam;native_error=[];subframes_finite=True
for view,vec in [('front_left',(1,-.7,.3)),('front_right',(-1,-.7,.3))]:
 back=Vector(vec).normalized();cam.location=center+back*4;cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler()
 for actor in ['skeletal']:
  o.hide_render=actor!='skeletal';dense.hide_render=actor!='dense';folder=OUT/f'{actor}-{view}';folder.mkdir(exist_ok=True)
  for i in range(121):
   s.frame_set(i);t=i/4;k=int(t);nextk=min(30,k+1);a=t-k;points=v[k]*(1-a)+v[nextk]*a;dense.data.vertices.foreach_set('co',points[ix].astype(np.float32).ravel());dense.data.update()
   if actor=='skeletal' and view=='front_left':
    dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);mesh=ev.to_mesh();coords=np.array([ev.matrix_world@p.co for p in mesh.vertices]);ev.to_mesh_clear();subframes_finite &= bool(np.isfinite(coords).all())
    if i%4==0:native_error.append(float(np.linalg.norm(coords-expected[i//4,ix],axis=1).max()))
   s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
assert subframes_finite and max(native_error)<1e-4
(OUT/'preview-review.json').write_text(json.dumps(dict(fps=24,frames=121,native_recovery_fps=nativefps,native_frames=31,native_export_max_error=max(native_error),all_subframes_finite=subframes_finite,camera_center=list(center),camera_scale=cd.ortho_scale,interpretation='Skeletal frames rendered from actual exported GLB animation; dense reference uses linear vertex interpolation. Presentation adds no recovered poses or temporal smoothing.',glb_sha256=hashlib.sha256((FIT/'dog-skintokens-jump.glb').read_bytes()).hexdigest(),limitations='Only native parity and subframe finiteness measured; contact/penetration and engine playback not accepted.'),indent=2)+'\n')
