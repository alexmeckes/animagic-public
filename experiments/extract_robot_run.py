"""Extract an independent Run action at its authored timing, with source evidence."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'animagic/blender'))
import json
import numpy as np
import bpy
from mathutils import Vector
from _common import (reset_scene, import_glb, single_armature, bones_dfs, mesh_objects,
                     bake_vertices, setup_world, setup_render, add_lights, add_camera,
                     render_animation_mp4, export_glb)
from animagic import vcache

out = Path('experiments/out/salvage_motion_prior/reference').resolve()
reset_scene(); scene = bpy.context.scene; scene.render.fps = 24
objects = import_glb(str(out/'RobotExpressive.glb')); arm = single_armature()
action = next(a for a in bpy.data.actions if a.name == 'Running')
arm.animation_data.action = action
arm.animation_data.action_slot = action.slots[0]
for track in arm.animation_data.nla_tracks: track.mute = True
start, end = map(float, action.frame_range); period = end-start
assert period > 2
bones = bones_dfs(arm); meshes = mesh_objects(objects)
rest = np.array([arm.matrix_world@b.head_local for b in bones])
rest_tail = np.array([arm.matrix_world@b.tail_local for b in bones])
A = np.array(arm.matrix_world.to_3x3()); Q = A/np.linalg.norm(A,axis=0)
R=[];P=[];vertices=[];basis=[]
for f in range(84):
    t = start + f % period
    scene.frame_set(int(t), subframe=t-int(t)); bpy.context.view_layer.update()
    R.append([Q@np.array((arm.pose.bones[b.name].matrix@b.matrix_local.inverted()).to_3x3())@Q.T for b in bones])
    P.append([arm.matrix_world@arm.pose.bones[b.name].head for b in bones])
    basis.append([np.array(arm.pose.bones[b.name].matrix_basis) for b in bones])
    deps = bpy.context.evaluated_depsgraph_get(); row=[]
    for mesh in meshes:
        ev=mesh.evaluated_get(deps);m=ev.to_mesh()
        row.extend([ev.matrix_world@v.co for v in m.vertices]);ev.to_mesh_clear()
    vertices.append(row)
R=np.array(R);P=np.array(P);vertices=np.array(vertices)
np.savez_compressed(out/'source_motion.npz',R=R,P=P,heads=rest,tails=rest_tail,
                    names=np.array([b.name for b in bones]),parents=np.array([bones.index(b.parent) if b.parent else -1 for b in bones]),
                    source_time_frames=start+np.arange(84)%period,fps=24,period_frames=period)
# Bake the sampled source poses into a separate action for repeatable source review.
sampled=bpy.data.actions.new('Run_Control_Sampled');arm.animation_data.action=sampled
for f in range(84):
    for j,b in enumerate(bones):
        from mathutils import Matrix
        pb=arm.pose.bones[b.name]
        pb.matrix_basis=Matrix(basis[f][j].tolist());pb.rotation_mode='QUATERNION'
        pb.keyframe_insert('location',frame=f+1);pb.keyframe_insert('rotation_quaternion',frame=f+1)
    bpy.context.view_layer.update()
scene.frame_start=1;scene.frame_end=84
export_glb(str(out/'source_run.glb'),animations=True)
verts,faces,counts=bake_vertices(meshes,1,84)
vcache.save(out/'source_bake.npz',verts,faces,fps=24,up='z',objects=counts)
error=float(np.linalg.norm(verts-vertices,axis=-1).max())
assert error < .0001, error
setup_world();add_lights();setup_render(size=512,samples=8)
scene.render.resolution_x=512;scene.render.resolution_y=288
pts=verts[::3,::3].reshape(-1,3);center=Vector(((pts.min(0)+pts.max(0))/2).tolist())
add_camera(center,Vector((1,2,.7)),float(np.linalg.norm(np.ptp(pts,axis=0))),points=pts,margin=1.15)
render_animation_mp4(str(out/'source_run.mp4'),1,84,24,size=None)
(out/'extraction.json').write_text(json.dumps(dict(action='Running',fps=24,period_frames=period,period_seconds=period/24,
 original_frame_range=[start,end],sampled_frames=84,source_mesh_rebake_max_error=error,
 names=[b.name for b in bones],source='https://github.com/mrdoob/three.js/blob/dev/examples/models/gltf/RobotExpressive/RobotExpressive.glb',
 attribution='Tomas Laulhe and Don McCurdy, CC0 per official Three.js skinning/morph example'),indent=2)+'\n')
print('SOURCE_CONTROL_EXTRACTED',period,error,flush=True)
