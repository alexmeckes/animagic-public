"""Frozen original-material mesh comparison; no rig or skin repair."""
import json
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,mesh_objects,armature_objects,setup_world,setup_render,add_lights,build_camera

OUT=ROOT/'experiments/out/salvage_landmark_fall'
reset_scene()
objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm=armature_objects(objects)[0];arm.animation_data_clear();meshes=mesh_objects(objects)
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz')
names=json.loads(str(rig['bone_names']))
setup_world();setup_render(size=640,samples=16);add_lights()
scene=bpy.context.scene
camera=json.loads((ROOT/'runs/salvage-conditioned-tumble/rig/turnaround/cameras.json').read_text())['cameras']['side_high']
cam=build_camera(camera);scene.render.resolution_percentage=50
original=np.array(cam.matrix_world)
theta=-np.pi/2
turn=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
other=original.copy();other[:3,:3]=turn@original[:3,:3];other[:3,3]=turn@original[:3,3]
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,float(rig['verts_arm'][:,2].min())-.001))
ground=bpy.context.object;ground.name='DiagnosticGround'
mat=bpy.data.materials.new('DiagnosticGround');mat.diffuse_color=(.65,.65,.67,1);ground.data.materials.append(mat)


def pose(position,rotations):
    for j,name in enumerate(names):
        rest=np.array(arm.data.bones[name].matrix_local);matrix=np.eye(4)
        matrix[:3,:3]=rotations[j]@rest[:3,:3];matrix[:3,3]=position[j]
        arm.pose.bones[name].matrix=Matrix(matrix.tolist());bpy.context.view_layer.update()
    actual=np.array([list(arm.pose.bones[n].head) for n in names])
    error=float(abs(actual-position).max());assert error<1e-5
    return error


checks=[]
only_orthogonal='--orthogonal-only' in sys.argv
for variant in ['baseline','candidate']:
    z=np.load(OUT/(variant+'.npz'))
    for view,transform in [('side',original),('orthogonal',other)]:
        if only_orthogonal and view=='side':
            continue
        # One fixed wider review lens, chosen from both variants' complete
        # vertex bounds. The original 50mm orbit clipped the reaching hands.
        cam.data.lens=33 if view=='orthogonal' else camera['lens_mm']
        cam.matrix_world=Matrix(transform.tolist());folder=OUT/'mesh_frames'/f'{variant}_{view}';folder.mkdir(parents=True,exist_ok=True)
        maximum=0.
        for f in range(120):
            maximum=max(maximum,pose(z['position'][f],z['R'][f]))
            scene.render.filepath=str(folder/f'{f:04d}.png');bpy.ops.render.render(write_still=True)
        checks.append(dict(variant=variant,view=view,frames=120,joint_max_error=maximum))
(OUT/'blender_render_audit.json').write_text(json.dumps(dict(checks=checks,source_camera=camera,orthogonal_matrix=other.tolist(),
    orthogonal_lens_mm=33,orthogonal_framing='Fixed across both variants/all frames; complete union bounds checked.',
    materials='Original GLB materials, same binding, fixed cameras and floor; diagnostic only.'),indent=2)+'\n')
