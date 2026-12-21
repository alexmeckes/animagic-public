"""Reimport the actual skeletal GLB and compare all native frames."""
from pathlib import Path
import bpy,numpy as np,json,hashlib,struct
from mathutils.kdtree import KDTree
FIT=Path(__file__).resolve().parents[1]/'experiments/out/dog_actionmesh_jump/articulated_paws/fit';path=FIT/'dog-skintokens-jump.glb';v=np.load(FIT/'export-reference.npy')
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;fps=float(json.loads((FIT.parents[1]/'input-provenance.json').read_text())['output_fps']);assert abs(fps-round(fps))<1e-8;s.render.fps=int(round(fps));s.render.fps_base=1;bpy.ops.import_scene.gltf(filepath=str(path));arms=[o for o in s.objects if o.type=='ARMATURE'];helpers={pb.custom_shape for a in arms for pb in a.pose.bones if pb.custom_shape};meshes=[o for o in s.objects if o.type=='MESH' and o not in helpers];assert len(arms)==1 and len(meshes)==1;o=meshes[0];assert o.data.shape_keys is None and any(m.type=='ARMATURE' for m in o.modifiers)
def coords(i):
 s.frame_set(i);dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);me=ev.to_mesh();x=np.array([ev.matrix_world@p.co for p in me.vertices]);ev.to_mesh_clear();return x
kd=KDTree(len(v[0]))
for i,p in enumerate(v[0]):kd.insert(p,i)
kd.balance();lookup=np.array([kd.find(p)[1] for p in coords(0)]);errors=[float(np.linalg.norm(coords(i)-v[i,lookup],axis=1).max()) for i in range(31)]
b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);assert len(j.get('skins',[]))==1 and not any(p.get('targets') for m in j['meshes'] for p in m['primitives'])
report=dict(passed=max(errors)<1e-4,max_vertex_error=max(errors),per_frame_max_error=errors,frames=31,fps=float(json.loads((FIT.parents[1]/'input-provenance.json').read_text())['output_fps']),skin_count=len(j['skins']),bone_count=len(j['skins'][0]['joints']),morph_targets=0,animation_count=len(j.get('animations',[])),glb_sha256=hashlib.sha256(b).hexdigest(),limits='Native Blender GLB reimport parity only; no other animation, contact or game-engine acceptance.')
(FIT/'roundtrip.json').write_text(json.dumps(report,indent=2)+'\n');print(report);assert report['passed']
