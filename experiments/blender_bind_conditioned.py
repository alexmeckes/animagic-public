"""Recover a saved conditioned rig on original render rows, without nearest transfer."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'animagic/blender'))
import bpy,numpy as np
from mathutils import Matrix
from _common import reset_scene,import_glb,mesh_objects,export_glb,make_parser,script_args,emit,fail
p=make_parser(__doc__);p.add_argument('--input',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--blend',required=True);a=p.parse_args(script_args())
z=np.load(a.data);names=z['bone_names'].tolist();w=z['weights'];v=z['verts'];reset_scene();objs=import_glb(a.input);meshes=mesh_objects(objs)
if w.shape!=(len(v),len(names)) or not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(1),1,atol=1e-7):fail('Invalid binding')
offset=0
for o in meshes:
 world=o.matrix_world.copy();world_v=np.array([list(world@x.co) for x in o.data.vertices]);n=len(world_v)
 if not np.allclose(world_v,v[offset:offset+n],atol=1e-6,rtol=0):fail('Original vertex row identity changed')
 o.parent=None;o.matrix_world=world
 for mod in list(o.modifiers):
  if mod.type=='ARMATURE':o.modifiers.remove(mod)
 o.data.transform(o.matrix_world);o.matrix_world=Matrix.Identity(4)
 for group in list(o.vertex_groups):o.vertex_groups.remove(group)
 offset+=n
if offset!=len(v):fail('Vertex count changed')
for o in list(bpy.data.objects):
 if o.type=='ARMATURE':bpy.data.objects.remove(o,do_unlink=True)
arm=bpy.data.objects.new('ConditionedRig',bpy.data.armatures.new('ConditionedRigData'));bpy.context.collection.objects.link(arm)
bpy.ops.object.select_all(action='DESELECT');arm.select_set(True);bpy.context.view_layer.objects.active=arm;bpy.ops.object.mode_set(mode='EDIT')
for i,name in enumerate(names):
 bone=arm.data.edit_bones.new(name);m=np.eye(4);m[:3,:3]=z['rest_rot'][i];m[:3,3]=z['heads'][i];bone.matrix=Matrix(m.tolist());bone.length=float(np.linalg.norm(z['tails'][i]-z['heads'][i]))
 if z['parents'][i]>=0:bone.parent=arm.data.edit_bones[names[int(z['parents'][i])]]
bpy.ops.object.mode_set(mode='OBJECT');offset=0
for o in meshes:
 groups=[o.vertex_groups.new(name=n) for n in names]
 for i in range(len(o.data.vertices)):
  for b in np.flatnonzero(w[offset+i]>0):groups[b].add([i],float(w[offset+i,b]),'REPLACE')
 o.parent=arm;mod=o.modifiers.new('Conditioned Skin','ARMATURE');mod.object=arm;offset+=len(o.data.vertices)
export_glb(a.out,animations=False);bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()))
emit({'ok':True,'out':a.out,'bones':len(names),'vertices':offset,'binding':'Saved predicted weights, verified original row identity, decoded conditioned skeleton; no heat binding or smoothing.'})
