"""Real Blender regression cases for the pinned upstream make_asset function.

Extract just the Blender functions, so testing object identity needs no model or
torch installation. Run original and patched parser sources as separate passes.
"""
import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import bpy
import numpy as np
from mathutils import Matrix, Vector


def main(parser, out, case=None):
    tree = ast.parse(Path(parser).read_text())
    selected = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['make_asset','get_armature']]
    assert len(selected)==2
    namespace = {'np':np,'bpy':bpy,'Matrix':Matrix,'Vector':Vector,'defaultdict':defaultdict}
    exec('from __future__ import annotations\n'+ '\n'.join(ast.unparse(n) for n in selected),namespace)
    make = namespace['make_asset']
    def asset():
        return SimpleNamespace(P=1,J=2,vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),
            faces=np.array([[0,1,2]]),vertex_bias=np.array([3]),face_bias=np.array([1]),
            mesh_names=['Body'],joints=np.array([[0.,0.,0.],[0.,1.,0.]]),
            tails=np.array([[0.,1.,0.],[0.,2.,0.]]),parents=np.array([-1,0]),root=0,dfs_order=[0,1],
            joint_names=['root','tip'],armature_name='Deckhand_Humanoid',
            skin=np.array([[1.,0.],[.25,.75],[0.,1.]]),matrix_world=np.eye(4),
            matrix_basis=None,matrix_local=None,get_vertex_slice=lambda i:slice(0,3),
            get_face_slice=lambda i:slice(0,1))
    def empty(name):
        obj=bpy.data.objects.new(name,None);bpy.context.scene.collection.objects.link(obj);return obj
    reports={}
    for case in ([case] if case else ['named_native','name_collision_and_orphan_data','existing_different_object_data_names','rebind_above_vertex_990']):
        if bpy.context.active_object is not None and bpy.context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.wm.read_factory_settings(use_empty=True);a=asset();decoy=None
        try:
            if case=='name_collision_and_orphan_data':
                bpy.data.armatures.new('Armature');decoy=empty(a.armature_name)
            if case=='rebind_above_vertex_990':
                a.vertices=np.tile(a.vertices,(334,1));a.faces=np.arange(1002).reshape(-1,3)
                a.vertex_bias=np.array([1002]);a.face_bias=np.array([334])
                a.get_vertex_slice=lambda i:slice(0,1002);a.get_face_slice=lambda i:slice(0,334)
                a.skin=np.tile([.4,.6],(1002,1));make(a)
                a.skin=np.tile([0.,1.],(1002,1))
            if case=='existing_different_object_data_names':
                # Construct the existing scene independently of the function
                # under test. Its object and data names deliberately disagree.
                bpy.ops.object.armature_add(enter_editmode=True)
                arm=bpy.context.active_object;arm.name='RigObject';arm.data.name='RigData'
                root=arm.data.edit_bones[0];root.name='root';root.head=(0,0,0);root.tail=(0,1,0)
                tip=arm.data.edit_bones.new('tip');tip.head=(0,1,0);tip.tail=(0,2,0);tip.parent=root
                bpy.ops.object.mode_set(mode='OBJECT');decoy=empty('RigData')
                bpy.context.view_layer.objects.active=decoy
                a.matrix_world[:3,3]=[.2,.3,1.]
            make(a,group_per_vertex=1 if case=='rebind_above_vertex_990' else -1)
            arm=namespace['get_armature']();body=bpy.data.objects['Body']
            assert arm is not None and body.parent==arm
            mods=[m for m in body.modifiers if m.type=='ARMATURE']
            assert len(mods)==1 and mods[0].object==arm
            assert np.allclose(np.array(arm.matrix_world),a.matrix_world)
            if decoy is not None: assert np.allclose(np.array(decoy.matrix_world),np.eye(4))
            for v,wanted in zip(body.data.vertices,a.skin):
                got={body.vertex_groups[g.group].name:g.weight for g in v.groups}
                assert np.allclose([got.get(n,0) for n in a.joint_names],wanted)
            reports[case]={'passed':True,'object_name':arm.name,'data_name':arm.data.name,
                'parent_and_modifier_reference_actual_object':True,'modifier_count':len(mods),'weights_preserved':True}
        except Exception as exc:
            reports[case]={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
    Path(out).write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(reports,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parser',required=True);p.add_argument('--out',required=True);p.add_argument('--case')
    main(**vars(p.parse_args(sys.argv[sys.argv.index('--')+1:])))
