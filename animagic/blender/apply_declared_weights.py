"""Apply a static weight table with exact positional and bone correspondence."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy,numpy as np
from mathutils.kdtree import KDTree
from _common import reset_scene,import_glb,mesh_objects,single_armature,export_glb,make_parser,script_args,emit,fail
p=make_parser('Replace skin weights');p.add_argument('--input',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True);p.add_argument('--blend',required=True);a=p.parse_args(script_args())
reset_scene();objs=import_glb(a.input);arm=single_armature();z=np.load(a.weights);names=list(z['bone_names']);weights=z['weights'];verts=z['verts']
if set(names)!={b.name for b in arm.data.bones}:fail('Bone correspondence differs')
if not np.isfinite(weights).all() or (weights<0).any() or not np.allclose(weights.sum(1),1,atol=1e-6):fail('Invalid weights')
tree=KDTree(len(verts))
for i,v in enumerate(verts):tree.insert(v,i)
tree.balance();worst=0
for o in mesh_objects(objs):
 for g in list(o.vertex_groups):o.vertex_groups.remove(g)
 groups=[o.vertex_groups.new(name=n) for n in names]
 for v in o.data.vertices:
  _,i,d=tree.find(o.matrix_world@v.co);worst=max(worst,d)
  if d>1e-5:fail('Surface correspondence differs')
  for b in np.flatnonzero(weights[i]>0):groups[b].add([v.index],float(weights[i,b]),'REPLACE')
export_glb(a.out,animations=False);bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()));emit({'ok':True,'out':a.out,'max_correspondence_error':worst})
