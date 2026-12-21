"""Inspect calibration poses on the actual saved GLB without changing its skin."""
import sys,json
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,mesh_objects,armature_objects,apply_tracking_material,setup_world,setup_render,add_lights,build_camera
OUT=ROOT/'experiments/out/salvage_mocapanything_memory'
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm=armature_objects(objects)[0];arm.animation_data_clear()
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']))
apply_tracking_material(mesh_objects(objects),arm,style='noise');setup_world();setup_render(size=576,samples=16);add_lights()
camera=json.loads((ROOT/'experiments/out/salvage_mocapanything_upstream_controls/cameras.json').read_text())['three_quarter']
# Wider review framing only. Camera rotation stays the memory camera; images are not model inputs.
camera['lens_mm']=55;cam=build_camera(camera)
scene=bpy.context.scene;scene.render.film_transparent=True;scene.render.image_settings.color_mode='RGBA'
known=np.load(OUT/'library.npz');folder=OUT/'calibration_renders';folder.mkdir(exist_ok=True);checks=[]
for i,label in enumerate(known['labels']):
    for j,name in enumerate(names):
        rest=np.array(arm.data.bones[name].matrix_local);m=np.eye(4)
        m[:3,:3]=known['R'][i,j]@rest[:3,:3];m[:3,3]=known['position'][i,j]
        arm.pose.bones[name].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
    actual=np.array([list(arm.pose.bones[n].head) for n in names]);error=float(abs(actual-known['position'][i]).max());assert error<1e-5
    scene.render.filepath=str(folder/f'{i:02d}.png');bpy.ops.render.render(write_still=True)
    checks.append(dict(label=str(label),blender_joint_max_error=error))
(OUT/'render_audit.json').write_text(json.dumps(dict(checks=checks,scope='Calibration pose/skeleton inspection only. No skin qualification; these images do not enter inference.'),indent=2)+'\n')
