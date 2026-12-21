"""Actual-mesh comparisons with frozen binding, including an unobservable wrist."""
import sys,json
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,mesh_objects,armature_objects,apply_tracking_material,setup_world,setup_render,add_lights,build_camera
OUT=ROOT/'experiments/out/salvage_geometric_decoder'
stage=sys.argv[sys.argv.index('--')+1]
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm=armature_objects(objects)[0];arm.animation_data_clear();meshes=mesh_objects(objects)
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']))
apply_tracking_material(meshes,arm,style='noise');setup_world();setup_render(size=576,samples=16);add_lights()
scene=bpy.context.scene;scene.render.film_transparent=True;scene.render.image_settings.color_mode='RGBA'
cameras=json.loads((ROOT/'experiments/out/salvage_mocapanything_upstream_controls/cameras.json').read_text())


def pose(position,R):
    for j,name in enumerate(names):
        rest=np.array(arm.data.bones[name].matrix_local);m=np.eye(4)
        m[:3,:3]=R[j]@rest[:3,:3];m[:3,3]=position[j]
        arm.pose.bones[name].matrix=Matrix(m.tolist());bpy.context.view_layer.update()
    actual=np.array([list(arm.pose.bones[n].head) for n in names]);error=float(abs(actual-position).max());assert error<1e-5
    return error


def verts():
    chunks=[];deps=bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh();a=np.empty(len(mesh.vertices)*3)
        mesh.vertices.foreach_get('co',a);m=np.array(evaluated.matrix_world)
        chunks.append(a.reshape(-1,3)@m[:3,:3].T+m[:3,3]);evaluated.to_mesh_clear()
    return np.concatenate(chunks)


if stage=='controls':
    z=np.load(OUT/'known_controls.npz');checks=[]
    for view,camera in cameras.items():
        build_camera(camera)
        for i,label in enumerate(z['labels']):
            meshes_pos=[]
            for variant,pkey,rkey in [('truth','target','truth_R'),('decoded','position','R')]:
                error=pose(z[pkey][i],z[rkey][i]);meshes_pos.append(verts())
                folder=OUT/'known_renders'/view/variant;folder.mkdir(parents=True,exist_ok=True)
                scene.render.filepath=str(folder/f'{i:02d}.png');bpy.ops.render.render(write_still=True)
            displacement=np.linalg.norm(meshes_pos[0]-meshes_pos[1],axis=-1)
            if i<6:assert displacement.max()<1e-5
            checks.append(dict(view=view,pose=str(label),joint_max_error=error,blender_mesh_mean=float(displacement.mean()),blender_mesh_max=float(displacement.max()),
                unobserved_wrist_control=bool(i==6)))
    (OUT/'blender_control_audit.json').write_text(json.dumps(dict(checks=checks,scope='Authored vs decoded motion on identical GLB binding. Existing skin defects are not qualified by equality.'),indent=2)+'\n')
elif stage=='fall':
    z=np.load(OUT/'fall.npz');camera=cameras['side'];camera['lens_mm']=55;cam=build_camera(camera)
    variants=[('learned','learned_position','learned_R'),('prototype','prototype_position','prototype_R'),('decoded','position','R'),('decoded_orthogonal','position','R')]
    original=np.array(cam.matrix_world);theta=-np.pi/2;turn=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
    other=original.copy();other[:3,:3]=turn@original[:3,:3];other[:3,3]=turn@original[:3,3]
    # Orthogonal mesh camera is a world-Z orbit; skeleton reviews label their camera-space orbit separately.
    checks=[]
    for variant,pkey,rkey in variants:
        cam.matrix_world=Matrix((other if variant.endswith('orthogonal') else original).tolist())
        folder=OUT/'fall_mesh_renders'/variant;folder.mkdir(parents=True,exist_ok=True)
        maximum=0.
        for i in range(64):
            maximum=max(maximum,pose(z[pkey][i],z[rkey][i]));scene.render.filepath=str(folder/f'{i:04d}.png');bpy.ops.render.render(write_still=True)
        checks.append(dict(variant=variant,frames=64,joint_max_error=maximum))
    (OUT/'blender_fall_audit.json').write_text(json.dumps(dict(checks=checks,camera_source=original.tolist(),camera_other=other.tolist(),scope='Diagnostic only; fixed root, same skin, no inferred floor/contact.'),indent=2)+'\n')
else:raise ValueError(stage)
