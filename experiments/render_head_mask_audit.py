"""Original mesh diagnostic; reuse unchanged baseline frames outside correction."""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import bpy
from mathutils import Matrix

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'animagic/blender'),str(ROOT)]
from _common import reset_scene,import_glb,armature_objects,setup_world,setup_render,add_lights,build_camera
OUT=ROOT/'experiments/out/salvage_head_structure'
CACHE=ROOT/'experiments/out/salvage_curve_fall'
reset_scene();objects=import_glb(ROOT/'runs/salvage-conditioned-tumble/rig/rigged.glb')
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

# Independent Blender emission render for the CPU semantic depth raster audit.
meshes=[o for o in objects if o.type=='MESH'];assert len(meshes)==1
mesh=meshes[0];labels=np.load(OUT/'triangle-labels.npy')
assert np.array_equal(np.array([list(p.vertices)for p in mesh.data.polygons]),rig['faces'])
mesh.data.materials.clear()
for name,color in [('other',(0,0,0,1)),('face',(1,0,0,1)),('cap',(0,1,0,1)),('eyes',(0,0,1,1))]:
    mat=bpy.data.materials.new(name);mat.use_nodes=True;nodes=mat.node_tree.nodes;nodes.clear()
    emission=nodes.new('ShaderNodeEmission');emission.inputs['Color'].default_value=color
    output=nodes.new('ShaderNodeOutputMaterial');mat.node_tree.links.new(emission.outputs[0],output.inputs['Surface'])
    mesh.data.materials.append(mat)
for poly,label in zip(mesh.data.polygons,labels):poly.material_index=int(label)
ground.hide_render=True
scene.world.use_nodes=True
scene.world.node_tree.nodes.get('Background').inputs['Color'].default_value=(0,0,0,1)
scene.render.film_transparent=False;scene.view_settings.view_transform='Standard'
cam.data.lens=camera['lens_mm'];cam.matrix_world=Matrix(original.tolist())
for name,path,f in [('neutral',CACHE/'candidate.npz',0),('landing',OUT/'structure.npz',53)]:
    z=np.load(path)
    for j,bone in enumerate(names):
        rest=np.array(arm.data.bones[bone].matrix_local);matrix=np.eye(4)
        matrix[:3,:3]=z['R'][f,j]@rest[:3,:3];matrix[:3,3]=z['position'][f,j]
        arm.pose.bones[bone].matrix=Matrix(matrix.tolist());bpy.context.view_layer.update()
    scene.render.filepath=str(OUT/('semantic-blender-'+name+'.png'));bpy.ops.render.render(write_still=True)
