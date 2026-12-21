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
OUT=ROOT/'experiments/out/salvage_walk_shoulder_fit'
CACHE=ROOT/'experiments/out/salvage_curve_fall'
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
arm=armature_objects(objects)[0];arm.animation_data_clear()
rig=np.load(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');names=json.loads(str(rig['bone_names']))
# Match original GLB vertices to the canonical rig, verify old weights, and apply only the patch.
patch=np.load(OUT/'weights.npz');reference=np.array(rig['verts_arm']);old=np.array(rig['weights']);new=patch['weights'];changed=patch['changed'];lookup={}
for i,co in enumerate(reference):lookup.setdefault(tuple(np.round(co,5)),[]).append(i)
from mathutils.kdtree import KDTree
tree=KDTree(len(reference))
for i,co in enumerate(reference):tree.insert(co,i)
tree.balance()
mesh_checks=[];nameidx={name:i for i,name in enumerate(names)}
for obj in objects:
    if obj.type!='MESH':continue
    transform=np.linalg.inv(np.array(arm.matrix_world))@np.array(obj.matrix_world)
    coords=np.array([list(v.co)for v in obj.data.vertices]);coords=coords@transform[:3,:3].T+transform[:3,3]
    mapping=[];distance=0.;weight_error=0.;modified=[]
    for vi,co in enumerate(coords):
        _,match,nearest_distance=tree.find(co);distance=max(distance,float(np.linalg.norm(reference[match]-co)));mapping.append(match)
        original=np.zeros(len(names))
        for g in obj.data.vertices[vi].groups:
            name=obj.vertex_groups[g.group].name
            if name in nameidx:original[nameidx[name]]+=g.weight
        weight_error=max(weight_error,float(abs(original-old[match]).max()))
        if changed[match]:modified.append(vi)
    assert distance<1e-6 and weight_error<2e-6,(distance,weight_error)
    for group in obj.vertex_groups:group.remove(modified)
    for vi in modified:
        for j in np.flatnonzero(new[mapping[vi]]):obj.vertex_groups[names[j]].add([vi],float(new[mapping[vi],j]),'REPLACE')
    mesh_checks.append(dict(name=obj.name,matched_vertices=len(mapping),modified_vertices=len(modified),rest_match_max=distance,original_weight_match_max=weight_error))
bpy.ops.object.select_all(action='DESELECT')
for obj in objects:obj.select_set(True)
bpy.context.view_layer.objects.active=arm
bpy.ops.export_scene.gltf(filepath=str(OUT/'rigged.glb'),export_format='GLB',use_selection=True,export_animations=False,export_skins=True)
(OUT/'weight-application.json').write_text(json.dumps(mesh_checks,indent=2)+'\n')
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
(OUT/'render-audit.json').write_text(json.dumps(dict(checks=checks,scope='Frozen original SkinTokens GLB and materials, same baseline cameras and floor. Coupled shoulder patch applied; no animation export.'),indent=2)+'\n')
