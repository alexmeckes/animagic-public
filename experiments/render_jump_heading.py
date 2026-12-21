"""Original-material character comparison for the continuous-curve trial."""
import json
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,mesh_objects,armature_objects,setup_world,setup_render,add_lights,build_camera

OUT=ROOT/'experiments/out/salvage_jump_heading_fix'
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm=armature_objects(objects)[0];arm.animation_data_clear();meshes=mesh_objects(objects)
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']))
setup_world();setup_render(size=640,samples=16);add_lights();scene=bpy.context.scene
camera=json.loads((ROOT/'runs/salvage-conditioned-tumble/rig/turnaround/cameras.json').read_text())['cameras']['side_high']
camera['lens_mm']=40
cam=build_camera(camera);scene.render.resolution_percentage=50
original=np.array(cam.matrix_world);theta=-np.pi/2
turn=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
other=original.copy();other[:3,:3]=turn@original[:3,:3];other[:3,3]=turn@original[:3,3]
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,float(rig['verts_arm'][:,2].min())-.001))
ground=bpy.context.object;ground.name='DiagnosticGround'
mat=bpy.data.materials.new('DiagnosticGround');mat.diffuse_color=(.65,.65,.67,1);ground.data.materials.append(mat)
variant=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'default'
checks=[]
for variant in [variant]:
    z=np.load(OUT/(variant+'.npz'))
    for view,transform in [('side',original),('orthogonal',other)]:
        cam.data.lens=33 if view=='orthogonal' else camera['lens_mm'];cam.matrix_world=Matrix(transform.tolist())
        folder=OUT/'mesh_frames'/f'{variant}_{view}';folder.mkdir(parents=True,exist_ok=True);maximum=0.
        for f in range(120):
            for j,name in enumerate(names):
                rest=np.array(arm.data.bones[name].matrix_local);matrix=np.eye(4)
                matrix[:3,:3]=z['R'][f,j]@rest[:3,:3];matrix[:3,3]=z['position'][f,j]
                arm.pose.bones[name].matrix=Matrix(matrix.tolist());bpy.context.view_layer.update()
            actual=np.array([list(arm.pose.bones[n].head)for n in names]);error=float(abs(actual-z['position'][f]).max())
            assert error<1e-5;maximum=max(maximum,error)
            scene.render.filepath=str(folder/f'{f:04d}.png');bpy.ops.render.render(write_still=True)
        checks.append(dict(variant=variant,view=view,frames=120,joint_max_error=maximum))
(OUT/(variant+'-render-audit.json')).write_text(json.dumps(dict(checks=checks,source_camera=camera,orthogonal_matrix=other.tolist(),
    orthogonal_lens_mm=33,materials='Original GLB materials and binding. Fixed cameras and floor. Diagnostic only.'),indent=2)+'\n')

# Bake the selected motion into an inspectable native Blender action.
z=np.load(OUT/(variant+'.npz'));scene.render.fps=24;scene.frame_start=1;scene.frame_end=120
arm.animation_data_clear()
for pb in arm.pose.bones:pb.rotation_mode='QUATERNION'
for f in range(120):
    scene.frame_set(f+1)
    for j,name in enumerate(names):
        rest=np.array(arm.data.bones[name].matrix_local);matrix=np.eye(4)
        matrix[:3,:3]=z['R'][f,j]@rest[:3,:3];matrix[:3,3]=z['position'][f,j]
        pb=arm.pose.bones[name];pb.matrix=Matrix(matrix.tolist());bpy.context.view_layer.update()
        pb.keyframe_insert(data_path='location',frame=f+1,group=name)
        pb.keyframe_insert(data_path='rotation_quaternion',frame=f+1,group=name)
        pb.keyframe_insert(data_path='scale',frame=f+1,group=name)
arm.animation_data.action.name='JumpHeadingFixed'
checks=[]
for f in [0,30,45,53,68,90,119]:
    scene.frame_set(f+1);bpy.context.view_layer.update()
    error=float(abs(np.array([list(arm.pose.bones[n].head)for n in names])-z['position'][f]).max())
    assert error<1e-5;checks.append(dict(source_frame=f,baked_joint_error=error))
cam.data.lens=40;cam.matrix_world=Matrix(original.tolist());scene.frame_set(54)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/(variant+'.blend')))
(OUT/(variant+'-bake-audit.json')).write_text(json.dumps(dict(action='Jump',checks=checks,
    limits='Native Blender action with sampled integer-frame checks; no GLB export/reimport or target-engine/subframe qualification.'),indent=2)+'\n')
