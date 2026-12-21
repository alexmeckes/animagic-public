"""Real Salvage armature, frozen human motion, two-view previews and native action."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
import bpy
from mathutils import Matrix,Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,single_armature,mesh_objects,setup_world,setup_render,add_lights,add_camera
OUT=ROOT/'experiments/out/salvage_sam_fall'
action='jump-turn' if '--jump-turn' in sys.argv else ('roll' if '--roll' in sys.argv else 'fall')
if action=='roll':OUT=ROOT/'experiments/out/salvage_sam_roll'
if action=='jump-turn':OUT=ROOT/'experiments/out/salvage_sam_jump_turn'
source=np.load(OUT/'fall.npz');R=source['R'];P=source['position'];names=list(source['bone_names']);geometry=np.load(OUT/'fall-geometry.npz')['vertices']
T=len(R)
lift=np.maximum(0,-geometry[:,:,2].min(1));adjusted=P.copy();adjusted[:,:,2]+=lift[:,None]
np.savez_compressed(OUT/'fall-floor.npz',R=R,position=adjusted,fps=24.,bone_names=names)
(OUT/'floor-adaptation.json').write_text(json.dumps(dict(method='Unilateral vertical translation from actual target LBS minimum; no lowering or forced contact when airborne.',lift=lift.tolist(),max_lift=float(lift.max()),max_frame_step=float(abs(np.diff(lift)).max()),limits='Preview floor from initial target sole registration; not calibrated source ground. Preserves all bone rotations and horizontal root travel. Does not solve hand contact or self-intersections.'),indent=2)+'\n')
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb');arm=single_armature();meshes=mesh_objects(objects);arm.animation_data_clear()
setup_world();setup_render(640,8);scene=bpy.context.scene;scene.render.resolution_y=360;scene.render.fps=24;add_lights()
h=np.load(OUT/'human.npz');HV=h['vertices'];HF=h['faces']
# Human-only display registration, constant, doesn't change the transferred animation.
HV=HV.copy();HV[:,:,2]-=HV[0,:,2].min()
mesh=bpy.data.meshes.new('Recovered human');mesh.from_pydata(HV[0].tolist(),[],HF.tolist());mesh.update();human=bpy.data.objects.new('Recovered human',mesh);scene.collection.objects.link(human)
mat=bpy.data.materials.new('Human clay');mat.diffuse_color=(.035,.18,.38,1);mat.use_nodes=True
bsdf=mat.node_tree.nodes.get('Principled BSDF');bsdf.inputs['Base Color'].default_value=mat.diffuse_color;bsdf.inputs['Roughness'].default_value=.75
human.data.materials.append(mat)
for poly in mesh.polygons:poly.use_smooth=True
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.0001));floor=bpy.context.object;floor.name='Preview ground - inferred placement';mat=bpy.data.materials.new('Ground');mat.diffuse_color=(.67,.69,.72,1);floor.data.materials.append(mat)
points=np.concatenate([geometry.reshape(-1,3), (geometry+lift[:,None,None]*np.array([0,0,1])).reshape(-1,3)])
# Fixed front-three-quarter and opposite side, fitted once across target trajectory.
views=[('side',(3,-1.2,1.1)),('other',(-1.5,-3,1.0))]
cameras={}
for actor,pts in [('target',points[::10]),('human',HV[:,::40].reshape(-1,3))]:
 center=Vector(((pts.min(0)+pts.max(0))/2).tolist())
 for view,direction in views:cameras[(actor,view)]=add_camera(center,Vector(direction),float(np.linalg.norm(np.ptp(pts,axis=0))),points=pts,margin=1.15)
rest={name:np.array(arm.data.bones[name].matrix_local) for name in names}
def pose(rot,pos):
 for j,name in enumerate(names):
  matrix=np.eye(4);matrix[:3,:3]=rot[j]@rest[name][:3,:3];matrix[:3,3]=pos[j]
  arm.pose.bones[name].matrix=Matrix(matrix.tolist());bpy.context.view_layer.update()
 actual=np.array([arm.pose.bones[n].head[:] for n in names]);error=float(abs(actual-pos).max());assert error<1e-5
 return error
def actual_min():
 deps=bpy.context.evaluated_depsgraph_get();minimum=1e9
 for obj in meshes:
  evaluated=obj.evaluated_get(deps);me=evaluated.to_mesh();coords=np.array([(evaluated.matrix_world@v.co)[:] for v in me.vertices]);minimum=min(minimum,float(coords[:,2].min()));evaluated.to_mesh_clear()
 return minimum
# Check analytical LBS adaptation against the actual imported mesh at every frame.
mins=[];joint_errors=[]
for i in range(T):
 joint_errors.append(pose(R[i],adjusted[i]));mins.append(actual_min())
assert min(mins)>-1e-4,('Analytic and actual skin differ',min(mins))
audit=[]
for actor in ['human','raw','adapted']:
 human.hide_render=actor!='human'
 for obj in meshes:obj.hide_render=actor=='human'
 for view,_ in views:
  scene.camera=cameras[('human' if actor=='human' else 'target',view)]
  folder=OUT/(actor+'_'+view);folder.mkdir(exist_ok=True)
  for i in range(T):
   if actor=='human':mesh.vertices.foreach_set('co',HV[i].astype(np.float32).ravel());mesh.update()
   else:pose(R[i],P[i] if actor=='raw' else adjusted[i])
   scene.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
  subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(OUT/(actor+'_'+view+'.mp4'))],check=True)
  audit.append(dict(actor=actor,view=view,frames=T,camera=np.array(scene.camera.matrix_world).tolist()))
# Known motion control through the same transfer, reviewed at its native timing.
known=np.load(OUT/'known-run.npz');human.hide_render=True
for obj in meshes:obj.hide_render=False
scene.camera=cameras[('target','other')];folder=OUT/'known-run';folder.mkdir(exist_ok=True)
for i in range(len(known['R'])):
 pose(known['R'][i],known['position'][i]);scene.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(float(known['fps'])),'-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(OUT/'known-run.mp4')],check=True)
# Bake exact frame samples into an inspectable Blender action.
scene.frame_start=1;scene.frame_end=T;scene.render.fps=24
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
last_quaternion={}
for i in range(T):
 scene.frame_set(i+1);pose(R[i],adjusted[i])
 for name in names:
  pb=arm.pose.bones[name]
  if action=='jump-turn':
   if name in last_quaternion and pb.rotation_quaternion.dot(last_quaternion[name])<0:pb.rotation_quaternion.negate()
   last_quaternion[name]=pb.rotation_quaternion.copy()
  for path in ['location','rotation_quaternion','scale']:pb.keyframe_insert(data_path=path,frame=i+1,group=name)
arm.animation_data.action.name='SAM Human '+action.title()+' - Salvage diagnostic'
if action=='jump-turn':
 for layer in arm.animation_data.action.layers:
  for strip in layer.strips:
   for bag in strip.channelbags:
    for curve in bag.fcurves:
     for key in curve.keyframe_points:key.interpolation='LINEAR'
errors=[]
for i in range(T):
 scene.frame_set(i+1);bpy.context.view_layer.update();errors.append(float(abs(np.array([arm.pose.bones[n].head[:] for n in names])-adjusted[i]).max()))
assert max(errors)<1e-5
scene.camera=cameras[('target','other')];scene.frame_set(1)
bpy.data.objects.remove(human,do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/('salvage-'+action+'.blend')))
(OUT/'render-audit.json').write_text(json.dumps(dict(views=audit,actual_target_min_z=min(mins),actual_target_min_z_per_frame=mins,joint_max_error=max(joint_errors),baked_joint_max_error=max(errors),interpolation=('LINEAR with quaternion sign continuity' if action=='jump-turn' else 'original keyframe interpolation'),known_control_frames=len(known['R']),known_control_fps=float(known['fps']),limits='Original Salvage GLB skin/materials; no skin edits. Native baked action, all integer samples checked. No engine, GLB roundtrip, subframe, contact or self-collision acceptance.'),indent=2)+'\n')
