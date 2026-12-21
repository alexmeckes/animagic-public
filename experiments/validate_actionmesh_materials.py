"""Blender GLB reimport parity against every native recovered frame."""
from pathlib import Path
import json,hashlib
import bpy,numpy as np
from mathutils.kdtree import KDTree
RAW=Path(__file__).resolve().parents[1]/'experiments/out/raccoon_actionmesh'
OUT=Path(__file__).resolve().parents[1]/'experiments/out/raccoon_actionmesh_materials'
v=np.load(RAW/'output/deformations_vertices.npy')
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.fps=8
bpy.ops.import_scene.gltf(filepath=str(OUT/'raccoon-actionmesh-textured.glb'))
obj=[o for o in s.objects if o.type=='MESH'];assert len(obj)==1;obj=obj[0]
assert obj.data.shape_keys is not None and obj.data.shape_keys.animation_data is not None
kd=KDTree(len(v[0]))
for i,p in enumerate(v[0]):kd.insert(p,i)
kd.balance();s.frame_set(0);deps=bpy.context.evaluated_depsgraph_get();evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh();coords=np.array([evaluated.matrix_world @ p.co for p in mesh.vertices]);evaluated.to_mesh_clear()
lookup=np.array([kd.find(p)[1] for p in coords]);errors=[]
for i in range(31):
 s.frame_set(i);deps.update();evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh();coords=np.array([evaluated.matrix_world @ p.co for p in mesh.vertices]);evaluated.to_mesh_clear();errors.append(float(np.linalg.norm(coords-v[i,lookup],axis=1).max()))
report=dict(check='Blender GLB roundtrip, all 31 native timestamps',frames=31,fps=8,max_vertex_error=max(errors),per_frame_max_error=errors,pass_threshold=1e-4,passed=max(errors)<1e-4,glb_sha256=hashlib.sha256((OUT/'raccoon-actionmesh-textured.glb').read_bytes()).hexdigest(),limitation='Blender importer check, not target engine playback; no skeleton or contacts checked')
(OUT/'roundtrip.json').write_text(json.dumps(report,indent=2)+'\n');print(report);assert report['passed']
