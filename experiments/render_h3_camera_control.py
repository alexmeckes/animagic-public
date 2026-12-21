"""Known frozen-pose images for the one-call H3 camera-control benchmark."""
import json
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,mesh_objects,armature_objects,setup_world,setup_render,add_lights,build_camera
OUT=ROOT/'experiments/out/h3_camera_control'
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm=armature_objects(objects)[0];arm.animation_data_clear();meshes=mesh_objects(objects)
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']))
known=np.load(ROOT/'experiments/out/salvage_mocapanything_upstream_controls/known_poses.npz')
k=list(known['labels']).index('left_step');P=known['position'][k];R=known['R'][k]
for j,name in enumerate(names):
    rest=np.array(arm.data.bones[name].matrix_local);mat=np.eye(4);mat[:3,:3]=R[j]@rest[:3,:3];mat[:3,3]=P[j]
    arm.pose.bones[name].matrix=Matrix(mat.tolist());bpy.context.view_layer.update()
actual=np.array([list(arm.pose.bones[n].head)for n in names]);error=float(abs(actual-P).max());assert error<1e-5
setup_world((1,1,1));setup_render(size=1280,samples=16);add_lights()
scene=bpy.context.scene;scene.render.film_transparent=True;scene.render.image_settings.color_mode='RGBA'
source=json.loads((ROOT/'runs/salvage-conditioned-tumble/rig/turnaround/cameras.json').read_text())['cameras']['side_high']
cam=build_camera(source);original=np.array(cam.matrix_world)
folder=OUT/'truth';folder.mkdir(exist_ok=True)
records=[]
# Render a complete angle bank so sign ambiguity is reported independently of
# pose preservation. Same known pose, lighting, lens and orbit center everywhere.
for angle in range(-180,180,15):
    theta=np.deg2rad(angle);turn=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
    mat=original.copy();mat[:3,:3]=turn@original[:3,:3];mat[:3,3]=turn@original[:3,3]
    cam.matrix_world=Matrix(mat.tolist());scene.render.filepath=str(folder/f'{angle:+04d}.png');bpy.ops.render.render(write_still=True)
    record=dict(source);record['matrix_world']=mat.tolist();record['location']=mat[:3,3].tolist();records.append(dict(angle=angle,camera=record,image=f'truth/{angle:+04d}.png'))
(OUT/'render_audit.json').write_text(json.dumps(dict(pose='left_step',pose_index=k,joint_max_error=error,source_camera=source,
    views=records,scope='Exact frozen SkinTokens mesh and original materials. Transparent background composited to white for fal. Ground is omitted to isolate character geometry.'),indent=2)+'\n')
np.savez_compressed(OUT/'known_pose.npz',position=P,R=R)
