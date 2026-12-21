"""Actual unchanged Salvage skins: SAM, MoCap joints, MoCap rotation-FK."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
import bpy
from mathutils import Matrix,Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,setup_world,setup_render,add_lights,mesh_objects
OUT=ROOT/'experiments/out/human_mocap_walk';FOLDER=OUT/'salvage'
reset_scene();setup_world();setup_render(1200,8);s=bpy.context.scene;s.render.resolution_y=450;s.render.fps=24;add_lights()
actors={}
for label in ['sam','mocap-joints','mocap-fk']:
    objs=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
    arm=next(o for o in objs if o.type=='ARMATURE');arm.animation_data_clear()
    z=np.load(FOLDER/f'{label}.npz');names=z['bone_names'].tolist()
    actors[label]=dict(objects=objs,arm=arm,meshes=mesh_objects(objs),z=z,names=names,rest=[np.array(arm.data.bones[n].matrix_local) for n in names])
def pose(actor,frame,offset):
    arm=actor['arm'];z=actor['z'];names=actor['names']
    for j,n in enumerate(names):
        m=np.eye(4);m[:3,:3]=z['R'][frame,j]@actor['rest'][j][:3,:3];m[:3,3]=z['position'][frame,j]+offset
        arm.pose.bones[n].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
    error=float(abs(np.array([arm.pose.bones[n].head[:] for n in names])-z['position'][frame]-offset).max())
    assert error<1e-5,error
    return error
bpy.ops.mesh.primitive_plane_add(size=200);floor=bpy.context.object;floor.name='Diagnostic floor - not contact acceptance'
mat=bpy.data.materials.new('Slate floor');mat.diffuse_color=(.62,.66,.71,1);floor.data.materials.append(mat)
camera_data=bpy.data.cameras.new('Shared orthographic camera');camera_data.type='ORTHO';camera_data.ortho_scale=3.0
camera=bpy.data.objects.new('Shared orthographic camera',camera_data);s.collection.objects.link(camera);s.camera=camera
maximum=0.;skin_min={label:[] for label in actors};audit=[]
for view,direction in [('side',[3,-1.5,1.0]),('other',[-1.5,-3,1.0])]:
    folder=FOLDER/view;folder.mkdir(exist_ok=True)
    direction=Vector(direction).normalized();right=np.array([-direction.y,direction.x,0.]);right/=np.linalg.norm(right)
    camera.location=Vector((0,0,.43))+direction*6;camera.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
    for i in range(145):
        for k,(label,actor) in enumerate(actors.items()):
            offset=right*(k-1)*.98
            maximum=max(maximum,pose(actor,i,offset))
            if view=='side':
                minimum=1e9;deps=bpy.context.evaluated_depsgraph_get()
                for obj in actor['meshes']:
                    ev=obj.evaluated_get(deps);mesh=ev.to_mesh()
                    minimum=min(minimum,min((ev.matrix_world@v.co).z for v in mesh.vertices));ev.to_mesh_clear()
                skin_min[label].append(minimum)
        s.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
    subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p',str(FOLDER/f'{view}.mp4')],check=True)
    audit.append(dict(view=view,camera_world=np.array(camera.matrix_world).tolist(),frames=145))
# Save one concrete diagnostic candidate, keeping raw predictions untouched.
primary=actors['mocap-joints']
for label,actor in actors.items():
    if label!='mocap-joints':
        for obj in actor['objects']:
            if obj.name in bpy.data.objects:bpy.data.objects.remove(obj,do_unlink=True)
arm=primary['arm'];last={}
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for i in range(145):
    s.frame_set(i+1);pose(primary,i,np.zeros(3))
    for n in primary['names']:
        pb=arm.pose.bones[n]
        if n in last and pb.rotation_quaternion.dot(last[n])<0:pb.rotation_quaternion.negate()
        last[n]=pb.rotation_quaternion.copy()
        for channel in ['location','rotation_quaternion','scale']:pb.keyframe_insert(channel,frame=i+1,group=n)
action=arm.animation_data.action;action.name='MoCap human walk - diagnostic full clip'
for layer in action.layers:
    for strip in layer.strips:
        for bag in strip.channelbags:
            for curve in bag.fcurves:
                for key in curve.keyframe_points:key.interpolation='LINEAR'
bake_error=0
for i in range(145):
    s.frame_set(i+1);bpy.context.view_layer.update()
    bake_error=max(bake_error,float(abs(np.array([arm.pose.bones[n].head[:] for n in primary['names']])-primary['z']['position'][i]).max()))
assert bake_error<1e-5
s.frame_start=1;s.frame_end=145;s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(FOLDER/'salvage-mocap-human-walk.blend'))
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True)
for obj in primary['meshes']:obj.select_set(True)
bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(FOLDER/'salvage-mocap-human-walk.glb'),export_format='GLB',use_selection=True,export_animations=True,export_skins=True,export_animation_mode='ACTIONS',export_anim_slide_to_zero=True,export_all_influences=True,export_frame_range=True,export_force_sampling=True)
(FOLDER/'render-audit.json').write_text(json.dumps(dict(views=audit,actual_armature_joint_max_error=maximum,baked_joint_max_error=bake_error,actual_skin_min_z={k:min(v) for k,v in skin_min.items()},actual_skin_min_z_per_frame=skin_min,scope='Actual original skin and material at every native frame, no skin edits. Full clip diagnostic export; no game loop, smoothing, collision acceptance or engine qualification.'),indent=2)+'\n')
