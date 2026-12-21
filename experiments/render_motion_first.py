"""Matched rigid-mannequin/current-skin review; diagnostic primitives, not assets."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
import bpy
from mathutils import Matrix,Vector
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'animagic/blender'))
from _common import reset_scene,import_glb,single_armature,setup_render,add_lights,add_camera
OUT=ROOT/'experiments/out/motion_first_diagnostic'
from animagic.rig import load_rig
rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');an=np.load(OUT/'mannequin.npz');names=list(an['names']);heads=an['heads'];parents=an['parents']
reset_scene();objects=import_glb(str(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb'));arm=single_armature();arm.animation_data_clear()
# Both displays share a world camera and floor. Offset only for side-by-side review.
arm.location.x+=.65
setup_render(960,8);sc=bpy.context.scene;sc.render.resolution_x=960;sc.render.resolution_y=540;add_lights()
def material(name,color):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);return m
blue=material('Rigid torso',(.08,.4,.65));left=material('Left limbs',(.12,.65,.5));right=material('Right limbs',(.9,.38,.12));white=material('Head',(.8,.84,.88));dark=material('Facing marker',(.04,.06,.1))
def ball(name,scale,mat):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8);o=bpy.context.object;o.name=name;o.scale=scale;o.data.materials.append(mat);return o
links=[]
for j,p in enumerate(parents):
 if p<0:continue
 bpy.ops.mesh.primitive_cylinder_add(vertices=10,radius=1,depth=2);o=bpy.context.object;o.name='Rigid_'+names[j];o.data.materials.append(left if names[j].startswith('L_') else right if names[j].startswith('R_') else blue);links.append((j,int(p),o))
head=ball('Head orientation',(.055,.055,.075),white);nose=ball('Facing',(.016,.023,.016),dark)
hips=ball('Pelvis',(.09,.047,.05),blue)
feet=[(names.index(s+'_Foot'),ball(s+'_foot',(.035,.08,.025),left if s=='L' else right)) for s in ['L','R']]
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.025));bpy.context.object.data.materials.append(material('Ground',(.7,.72,.75)))
cam=add_camera(Vector((0,0,.4)),Vector((1,-3,1.5)),2.4,lens=50,margin=1.08)
# Fixed cameras fitted once to all three trajectories, including proxy extents.
points=[]
for case in ['known_run','decoded_fall','recovered_fall']:
 for actor,offset in [('human',[-.65,0,0]),('target',[.65,0,0])]:
  z=np.load(OUT/case/f'{actor}.npz');P=z['position']+np.array(offset)
  points.extend([P.reshape(-1,3)+np.array([x,y,z]) for x in [-.12,.12] for y in [-.12,.12] for z in [-.12,.12]])
pts=np.concatenate(points);center=Vector(((pts.min(0)+pts.max(0))/2).tolist())
cameras={view:add_camera(center,Vector(direction),float(np.linalg.norm(np.ptp(pts,axis=0))),lens=50,points=pts,margin=1.08)
 for view,direction in [('front',(1,-3,1.5)),('other',(-3,1,1.5))]}
audit=[]
for case in ['known_run','decoded_fall','recovered_fall']:
 h=np.load(OUT/case/'human.npz');t=np.load(OUT/case/'target.npz');T=len(h['R']);fps=float(h['fps'])
 for view,direction in [('front',(1,-3,1.5)),('other',(-3,1,1.5))]:
  cam=cameras[view];sc.camera=cam
  folder=OUT/case/f'{view}_frames';folder.mkdir(exist_ok=True);maximum=0
  for f in range(T):
   for j,n in enumerate(names):
    rest=np.array(arm.data.bones[n].matrix_local);mat=np.eye(4);mat[:3,:3]=t['R'][f,j]@rest[:3,:3];mat[:3,3]=t['position'][f,j]
    arm.pose.bones[n].matrix=Matrix(mat.tolist());bpy.context.view_layer.update()
   actual=np.array([arm.pose.bones[n].head[:] for n in names]);error=float(abs(actual-t['position'][f]).max());assert error<1e-5;maximum=max(maximum,error)
   P=h['position'][f]+np.array([-.65,0,0]);G=h['R'][f]
   for j,p,o in links:
    v=Vector((P[j]-P[p]).tolist());o.location=(P[j]+P[p])/2;o.rotation_mode='QUATERNION';o.rotation_quaternion=v.to_track_quat('Z','Y');rad=.019 if 'arm' in names[j] or 'Hand' in names[j] else .028
    if names[j] in ['Waist','Spine01','Spine02','Neck']:rad=.045
    o.scale=(rad,rad,v.length/2)
   k=names.index('Head');head.location=P[k]+G[k]@np.array([0,0,.04]);head.rotation_mode='QUATERNION';head.rotation_quaternion=Matrix(G[k]).to_quaternion();nose.location=P[k]+G[k]@np.array([0,-.06,.04])
   hips.location=P[0];hips.rotation_mode='QUATERNION';hips.rotation_quaternion=Matrix(G[0]).to_quaternion()
   for j,o in feet:o.location=P[j]+G[j]@np.array([0,-.025,-.02]);o.rotation_mode='QUATERNION';o.rotation_quaternion=Matrix(G[j]).to_quaternion()
   sc.render.filepath=str(folder/f'{f:04d}.png');bpy.ops.render.render(write_still=True)
  for suffix,rate in [('',fps),('-slow',fps/2)]:
   subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(rate),'-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(OUT/case/f'{view}{suffix}.mp4')],check=True)
  audit.append(dict(case=case,view=view,frames=T,fps=fps,blender_joint_max_error=maximum,camera_world=np.array(cam.matrix_world).tolist()))
(OUT/'render-audit.json').write_text(json.dumps(dict(checks=audit,scope='Rigid primitive human-proportion mannequin at left; original SkinTokens character posed through real armature at right. Source-conditioned fall, not canonical inference. No skin edits, contact clamping, animated export or engine qualification.'),indent=2)+'\n')
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'diagnostic.blend'))
