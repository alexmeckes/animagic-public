"""Save the calibrated SkinTokens bind as a reusable neutral character asset."""
from pathlib import Path
import json
import sys
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.kdtree import KDTree

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig

OUT=ROOT/'experiments/out/dog_skintokens_calibration'
r=load_rig(OUT/'rig_data.npz')
if '--check-only' not in sys.argv:
    assert not (OUT/'calibrated-rig.glb').exists(),'Preserve completed bind export'
    bpy.ops.wm.open_mainfile(filepath=str(OUT/'hop/orientation/dog-turn-hop-structure.blend'))
    arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    arm.animation_data_clear()
    for pb in arm.pose.bones:pb.matrix_basis=Matrix.Identity(4)
    bpy.context.view_layer.update()
    obj=next(o for o in bpy.context.scene.objects if o.type=='MESH')
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh()
    vertices=np.array([ev.matrix_world@v.co for v in me.vertices]);ev.to_mesh_clear()
    error=float(np.linalg.norm(vertices-r.verts_world,axis=1).max());assert error<1e-6
    (OUT/'neutral-native-check.json').write_text(json.dumps(dict(neutral_skin_error=error)))
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'calibrated-rig.blend'))
    bpy.ops.export_scene.gltf(filepath=str(OUT/'calibrated-rig.glb'),export_format='GLB',export_animations=False)
else:
    error=None  # Prior native assertion passed; do not fabricate its unsaved value.
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(OUT/'calibrated-rig.glb'))
arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
obj=next(o for o in bpy.context.scene.objects if o.type=='MESH')
tree=KDTree(len(r.verts_world))
for i,v in enumerate(r.verts_world):tree.insert(v,i)
tree.balance();dist=[];weight_error=0.
for v in obj.data.vertices:
    _,idx,d=tree.find(obj.matrix_world@v.co);dist.append(d)
    w=np.zeros(r.n_bones)
    for group in v.groups:
        name=obj.vertex_groups[group.group].name
        if name in r.bone_names:w[r.bone_names.index(name)]=group.weight
    weight_error=max(weight_error,float(abs(w-r.weights[idx]).max()))
print('NEUTRAL REIMPORT',max(dist),'WEIGHT',weight_error,flush=True)
assert max(dist)<1e-6 and weight_error<1e-6
(OUT/'neutral-export-check.json').write_text(json.dumps(dict(neutral_skin_error=error,
    reimport_rest_error=max(dist),reimport_weight_error=weight_error,joints=len(arm.pose.bones),
    animations=0,passed=True,limitation='Reusable calibration candidate, not generally qualified anatomy or deformation.'),indent=2)+'\n')
