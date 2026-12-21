"""Actual walk mesh before/after source-guided relaxed arm swing."""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import bpy
from mathutils import Matrix

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,armature_objects,setup_world,setup_render,add_lights,build_camera
OUT=ROOT/'experiments/out/salvage_walk_full_body_clearance'
CACHE=ROOT/'experiments/out/salvage_curve_fall'
reset_scene();objects=import_glb(ROOT/'experiments/out/salvage_walk_crotch_fit/rigged.glb')
arm=armature_objects(objects)[0];arm.animation_data_clear()
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']))
setup_world();setup_render(size=640,samples=16);add_lights();scene=bpy.context.scene
camera=json.loads((ROOT/'runs/salvage-conditioned-tumble/rig/turnaround/cameras.json').read_text())['cameras']['side_high']
cam=build_camera(camera);scene.render.resolution_percentage=50
audit=json.loads((CACHE/'blender_render_audit.json').read_text())
original=np.array(camera['matrix_world']);other=np.array(audit['orthogonal_matrix'])
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,float(rig['verts_arm'][:,2].min())-.001))
ground=bpy.context.object;ground.name='DiagnosticGround'
mat=bpy.data.materials.new('DiagnosticGround');mat.diffuse_color=(.65,.65,.67,1);ground.data.materials.append(mat)
checks=[]
for variant in ['candidate']:
    z=np.load(OUT/(variant+'.npz'))
    for view,transform in [('side',original),('orthogonal',other)]:
        cam.data.lens=33 if view=='orthogonal' else camera['lens_mm'];cam.matrix_world=Matrix(transform.tolist())
        folder=OUT/'mesh_frames'/f'{variant}_{view}';folder.mkdir(parents=True,exist_ok=True)
        maximum=0.;rendered=[]
        for f in range(64):
            destination=folder/f'{f:04d}.png'
            for j,name in enumerate(names):
                rest=np.array(arm.data.bones[name].matrix_local);matrix=np.eye(4)
                matrix[:3,:3]=z['R'][f,j]@rest[:3,:3];matrix[:3,3]=z['position'][f,j]
                arm.pose.bones[name].matrix=Matrix(matrix.tolist());bpy.context.view_layer.update()
            error=float(abs(np.array([list(arm.pose.bones[n].head)for n in names])-z['position'][f]).max())
            assert error<1e-5;maximum=max(maximum,error)
            scene.render.filepath=str(destination);bpy.ops.render.render(write_still=True);rendered.append(f)
        checks.append(dict(variant=variant,view=view,rendered_frames=rendered,reused_frames=0,joint_max_error=maximum))
for view in ['side','orthogonal']:
    origin=ROOT/'experiments/out/salvage_walk_reattach_arms/mesh_frames'/f'candidate_{view}'
    folder=OUT/'mesh_frames'/f'baseline_{view}';folder.mkdir(parents=True,exist_ok=True)
    for f in range(64):
        src=origin/f'{f:04d}.png';dst=folder/src.name;shutil.copy2(src,dst)
        assert src.read_bytes()==dst.read_bytes()
    checks.append(dict(variant='baseline',view=view,rendered_frames=[],reused_frames=64,source=str(origin),byte_identity_verified=True))
(OUT/'render-audit.json').write_text(json.dumps(dict(checks=checks,scope='Frozen patched SkinTokens GLB and materials, same baseline cameras and floor. Coupled torso motion; no skin changes or animation export.'),indent=2)+'\n')
