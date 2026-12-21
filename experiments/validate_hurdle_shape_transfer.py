"""Reimport the delivered GLB and check native and interpolated timestamps."""
from pathlib import Path
import json,hashlib,struct
import bpy,numpy as np
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer';DENSE=OUT/'dense'
def glb_images(path):
 b=path.read_bytes();n,t=struct.unpack_from('<II',b,12);d=json.loads(b[20:20+n]);start=20+n;size,kind=struct.unpack_from('<II',b,start);binary=b[start+8:start+8+size];images=[]
 for im in d.get('images',[]):
  view=d['bufferViews'][im['bufferView']];offset=view.get('byteOffset',0);images.append(hashlib.sha256(binary[offset:offset+view['byteLength']]).hexdigest())
 return images,d
v=np.load(DENSE/'export-reference.npy');bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.fps=6;s.render.fps_base=1
bpy.ops.import_scene.gltf(filepath=str(DENSE/'dog-dense-transfer.glb'));objs=[o for o in s.objects if o.type=='MESH'];assert len(objs)==1;obj=objs[0];assert obj.data.shape_keys is not None and obj.data.shape_keys.animation_data is not None
assert not any(o.type=='ARMATURE' for o in s.objects)
def coords(t):
 s.frame_set(int(t),subframe=float(t-int(t)));deps=bpy.context.evaluated_depsgraph_get();deps.update();o=obj.evaluated_get(deps);m=o.to_mesh();p=np.array([o.matrix_world@x.co for x in m.vertices]);o.to_mesh_clear();return p
kd=KDTree(len(v[0]))
for i,p in enumerate(v[0]):kd.insert(p,i)
kd.balance();rest=coords(0);index=np.array([kd.find(p)[1] for p in rest]);errors=[]
for t in np.arange(0,30.01,.5):
 a=int(t);b=min(a+1,30);u=t-a;expected=((1-u)*v[a]+u*v[b])[index];errors.append(dict(time_seconds=float(t/6),max_vertex_error=float(np.linalg.norm(coords(t)-expected,axis=1).max())))
original_images,_=glb_images(OUT/'original-generated.glb');exported_images,g=glb_images(DENSE/'dog-dense-transfer.glb');duration=max(g['accessors'][p['input']]['max'][0] for a in g['animations'] for p in a['samplers']);error=max(x['max_vertex_error'] for x in errors)
report=dict(check='GLB Blender reimport at 31 native and30 half-frame timestamps',fps=6,duration_seconds=duration,max_vertex_error=error,per_timestamp=errors,original_texture_bytes_exact=sorted(original_images)==sorted(exported_images),export_uv_layer=bool(obj.data.uv_layers.active),export_materials=len(obj.data.materials),representation='Morph-target surface animation; no skeleton',pass_threshold=1e-4,passed=bool(error<1e-4 and abs(duration-5)<1e-6 and sorted(original_images)==sorted(exported_images)),glb_sha256=hashlib.sha256((DENSE/'dog-dense-transfer.glb').read_bytes()).hexdigest(),limitation='Blender reimport, not target-engine playback or contact/collision qualification')
(DENSE/'roundtrip.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:x for k,x in report.items() if k!='per_timestamp'},indent=2));assert report['passed']
