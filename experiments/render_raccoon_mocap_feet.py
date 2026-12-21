"""Nonhuman foot cleanup: frozen geometric baseline versus leg-only smoothing."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
import bpy
from mathutils import Matrix,Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/raccoon_mocap_feet_bounded';r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz')
reset_scene();setup_world((.7,.73,.78));setup_render(1200,8);s=bpy.context.scene;s.render.resolution_y=480;s.render.fps=48;add_lights()
actors={}
for name in ['baseline','smooth']:
    objs=import_glb(ROOT/'runs/raccoon-fresh/rig/rigged.glb');arm=next(o for o in objs if o.type=='ARMATURE');arm.animation_data_clear()
    actors[name]=dict(objects=objs,arm=arm,meshes=mesh_objects(objs),motion=np.load(OUT/name/'motion.npz'),rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names])
def pose(a,i,offset):
    for j,n in enumerate(r.bone_names):
        m=np.eye(4);m[:3,:3]=a['motion']['R'][i,j]@a['rest'][j][:3,:3];m[:3,3]=a['motion']['position'][i,j]+offset
        a['arm'].pose.bones[n].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
    error=float(abs(np.array([a['arm'].pose.bones[n].head[:] for n in r.bone_names])-a['motion']['position'][i]-offset).max());assert error<1e-5
    return error
cameras=json.loads((ROOT/'runs/raccoon-fresh/rig/turnaround/cameras.json').read_text())['cameras']
camdata=bpy.data.cameras.new('Comparison');camdata.type='ORTHO';camdata.ortho_scale=2.85
cam=bpy.data.objects.new('Comparison',camdata);s.collection.objects.link(cam);s.camera=cam
maxerror=0.;views=[]
for view in ['side_high','three_quarter']:
    direction=Vector(np.array(cameras[view]['matrix_world'])[:3,2].tolist()).normalized()
    right=np.array([-direction.y,direction.x,0.]);right/=np.linalg.norm(right)
    center=Vector((0,.04,.30));cam.location=center+direction*6;cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
    folder=OUT/('mesh-'+view);folder.mkdir(exist_ok=False)
    for i in range(383):
        for k,a in enumerate(actors.values()):maxerror=max(maxerror,pose(a,i,right*(k-.5)*1.4))
        s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
    subprocess.run(['ffmpeg','-y','-v','error','-framerate','48','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p',str(OUT/f'mesh-{view}.mp4')],check=True)
    views.append(dict(view=view,camera_world=np.array(cam.matrix_world).tolist(),frames=383))
# Diagnostic joint-driven action on the original bone names and skin.
for obj in actors['baseline']['objects']:
    if obj.name in bpy.data.objects:bpy.data.objects.remove(obj,do_unlink=True)
a=actors['smooth'];arm=a['arm'];last={}
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for i in range(383):
    s.frame_set(i+1);pose(a,i,np.zeros(3))
    for n in r.bone_names:
        pb=arm.pose.bones[n]
        if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
        last[n]=pb.rotation_quaternion.copy()
        for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(channel,frame=i+1,group=n)
arm.animation_data.action.name='MoCap raccoon walk - feet smoothed'
for layer in arm.animation_data.action.layers:
    for strip in layer.strips:
        for bag in strip.channelbags:
            for curve in bag.fcurves:
                for key in curve.keyframe_points:key.interpolation='LINEAR'
s.frame_start=1;s.frame_end=383;s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'raccoon-mocap-feet-smooth.blend'))
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True)
for obj in a['meshes']:obj.select_set(True)
bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(OUT/'raccoon-mocap-feet-smooth.glb'),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_animation_mode='ACTIONS',export_anim_slide_to_zero=True,export_all_influences=True,export_frame_range=True,export_force_sampling=True)
(OUT/'render-audit.json').write_text(json.dumps(dict(joint_max_error=maxerror,views=views,skin='Actual original 36-bone SkinTokens binding and natural materials; no edits',scope='Root-relative foot smoothing candidate. Left frozen geometric baseline, right filtered local legs with smooth interpolation; both 48 FPS. Body/head/tail/root native keys unchanged. No floor/root recovery or contact acceptance.'),indent=2)+'\n')
