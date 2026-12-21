"""Render fixed before/after challenges on the actual original armature."""
from pathlib import Path
import json
import sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender'),str(ROOT/'experiments')]
from _common import reset_scene,import_glb,mesh_objects,setup_world,setup_render,add_lights
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/dog_skintokens_calibration'
BASE=ROOT/'experiments/out/dog_turn_hop_structure/orientation'

z=np.load(OUT/'probes.npz');names=list(z['held_names'])
selected=['front_left_15_flex_55','front_right_5_flex_55','hind_left_24_flex_55',
          'hind_right_29_flex_55','crouch','asymmetric_landing']
reset_scene();objs=import_glb(ROOT/'experiments/out/dog_actionmesh/skintokens/raw_transfer.glb')
arm=next(o for o in objs if o.type=='ARMATURE');obj=mesh_objects(objs)[0]
arm.animation_data_clear()
setup_world((.24,.29,.36));setup_render(800,16);add_lights()
s=bpy.context.scene
cd=bpy.data.cameras.new('Probe camera');cd.type='ORTHO';cd.ortho_scale=1.08
cam=bpy.data.objects.new('Probe camera',cd);s.collection.objects.link(cam);s.camera=cam
expected={'baseline':z['baseline'],'candidate':np.load(OUT/'candidate-probes.npz')['vertices']}
errors=[]
for variant,path in [('baseline',BASE/'rig_data.npz'),('candidate',OUT/'rig_data.npz')]:
    r=load_rig(path)
    for group in list(obj.vertex_groups):
        if group.name in r.bone_names:obj.vertex_groups.remove(group)
    for j,n in enumerate(r.bone_names):
        group=obj.vertex_groups.new(name=n)
        for i in np.flatnonzero(r.weights[:,j]>0):group.add([int(i)],float(r.weights[i,j]),'REPLACE')
    rest=[np.array(arm.data.bones[n].matrix_local) for n in r.bone_names]
    for name in selected:
        k=names.index(name)
        for j,n in enumerate(r.bone_names):
            mat=np.eye(4);mat[:3,:3]=z['held_R'][k,j]@rest[j][:3,:3];mat[:3,3]=z['held_position'][k,j]
            arm.pose.bones[n].matrix=Matrix(mat.tolist());bpy.context.view_layer.update()
        ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh()
        vertices=np.array([ev.matrix_world@v.co for v in me.vertices]);ev.to_mesh_clear()
        err=float(np.linalg.norm(vertices-expected[variant][k],axis=1).max());errors.append(err)
        assert err<1e-5,(variant,name,err)
        for view,direction in [('quarter',(1,-.55,.28)),('opposite',(-1,-.55,.28))]:
            back=Vector(direction).normalized();cam.location=Vector((0,0,.28))+back*4
            cam.rotation_euler=(-back).to_track_quat('-Z','Y').to_euler()
            folder=OUT/f'probes-{view}';folder.mkdir(exist_ok=True)
            s.render.filepath=str(folder/f'{name}-{variant}.png');bpy.ops.render.render(write_still=True)
(OUT/'probe-render-check.json').write_text(json.dumps(dict(names=selected,views=['quarter','opposite'],
    skin_max_error=max(errors),actual_armature=True,motion_identical_between_weights=True),indent=2)+'\n')
