"""Actual GLB articulated renders plus independent Blender head-position audit."""
import sys,json
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,mesh_objects,armature_objects,apply_tracking_material,setup_world,setup_render,add_lights,build_camera
OUT=ROOT/'experiments/out/salvage_mocapanything_upstream_controls'
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm=armature_objects(objects)[0];meshes=mesh_objects(objects)
arm.animation_data_clear()
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']))
assert np.allclose(np.array(arm.matrix_world),np.eye(4),atol=1e-6)
resterror=max(np.max(abs(np.array(arm.data.bones[n].head_local)-rig['heads'][j])) for j,n in enumerate(names));assert resterror<1e-5
apply_tracking_material(meshes,arm,style='noise');setup_world();setup_render(size=576,samples=16);add_lights()
scene=bpy.context.scene;scene.render.film_transparent=True;scene.render.image_settings.color_mode='RGBA'
known=np.load(OUT/'known_poses.npz');cameras=json.loads((OUT/'cameras.json').read_text());checks=[]
for view,camera in cameras.items():
    cam=build_camera(camera);folder=OUT/'renders'/view;folder.mkdir(parents=True,exist_ok=True)
    for i,label in enumerate(known['labels']):
        for j,name in enumerate(names):
            rest=np.array(arm.data.bones[name].matrix_local);m=np.eye(4)
            m[:3,:3]=known['R'][i,j]@rest[:3,:3];m[:3,3]=known['position'][i,j]
            arm.pose.bones[name].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
        actual=np.array([list(arm.pose.bones[n].head) for n in names]);error=float(abs(actual-known['position'][i]).max());assert error<1e-5
        scene.render.filepath=str(folder/f'{label}.png');bpy.ops.render.render(write_still=True)
        checks.append(dict(view=view,pose=str(label),blender_joint_max_error=error))
(OUT/'render_audit.json').write_text(json.dumps(dict(rest_head_error=float(resterror),checks=checks,scope='Known skeleton matrices on the actual saved binding. Mesh appearance reviewed as a control, not deformation qualification.'),indent=2)+'\n')
