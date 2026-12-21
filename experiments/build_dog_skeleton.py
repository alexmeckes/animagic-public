"""Anatomical dog skeleton and static automatic binding; frozen dense motion untouched."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects
BASE=ROOT/'experiments/out/dog_actionmesh';OUT=BASE/'skeletal';OUT.mkdir(exist_ok=True)
assert not (OUT/'binding.npz').exists(),'Preserve completed binding.'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
landmarks=json.loads((BASE/'target-landmarks.json').read_text());point={a['name']:a['target'] for a in landmarks['landmarks']}
bones=[]
def add(n,a,b,p=None):bones.append(dict(name=n,head=point[a],tail=point[b],parent=p))
add('pelvis','pelvis','spine');add('spine','spine','chest','pelvis');add('chest','chest','neck','spine');add('neck','neck','head','chest');add('head','head','snout','neck')
add('tail_base','tail_base','tail_mid','pelvis');add('tail_mid','tail_mid','tail_upper','tail_base');add('tail_tip','tail_upper','tail_tip','tail_mid')
for side in ['left','right']:
 add(f'ear_{side}',f'ear_base_{side}',f'ear_tip_{side}','head')
 for limb,joints,parent in [('front',['shoulder','elbow','wrist','paw','toe'],'chest'),('hind',['hip','knee','hock','paw','toe'],'pelvis')]:
  for a,b in zip(joints[:-1],joints[1:]):
   name=f'{limb}_{a}_{side}';add(name,f'{limb}_{a}_{side}',f'{limb}_{b}_{side}',parent);parent=name
protocol=dict(date='2026-09-16',hypothesis='An anatomical fixed-length skeleton with static automatic skin weights can approximate the saved dense dog trot without new motion recovery.',path='Saved ActionMesh dense original-mesh motion -> skeletal fit',services='Local Blender bone heat binding and local CPU optimization only; no new GPU, SkinTokens, SAM or generation.',bones=bones,binding='Bone heat weights on six-decimal welded original rest geometry, expanded to original UV vertices, largest four normalized influences.',fit='Fixed skin and bone lengths; optimize local rotations and root translation against every native dense frame. No per-bone translation/scale, morph residuals or smoothing.',gates=dict(vertex_p95_over_height_max=.03,paw_center_p95_over_height_max=.03,paw_stride_ratio_min=.85,paw_stride_ratio_max=1.15,opening_error_max=1e-6),limits=['Skeleton placement is inferred from prior reviewed anatomical landmarks.','One action does not qualify the binding for other animations.','Contact, collision, subframe and target-engine qualification separate.'],hashes={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'dense/candidate.npz',BASE/'target-landmarks.json',BASE/'original-mesh.npz',ROOT/'assets/gen/dog_actionmesh/dog.glb',Path(__file__)]})
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
reset_scene();objs=import_glb(ROOT/'assets/gen/dog_actionmesh/dog.glb');o=mesh_objects(objs)[0];pre=json.loads((BASE/'model-preflight.json').read_text())['original_to_normalized'];C=np.eye(4);C[:3,:3]*=pre['scale'];C[:3,3]=-np.array(pre['subtract_translation'])*pre['scale'];M=Matrix(C.tolist())@o.matrix_world
x=np.array([M@v.co for v in o.data.vertices]);o.matrix_world=Matrix.Identity(4);o.data.vertices.foreach_set('co',x.astype(np.float32).ravel());o.data.update()
for obj in objs:
 if obj!=o:bpy.data.objects.remove(obj,do_unlink=True)
faces=np.array([p.vertices[:] for p in o.data.polygons]);assert len(faces)==40000
_,first,inv=np.unique(np.round(x,6),axis=0,return_index=True,return_inverse=True)
mesh=bpy.data.meshes.new('Binding surface');mesh.from_pydata(x[first].tolist(),[],inv[faces].tolist());mesh.update();temp=bpy.data.objects.new('Binding surface',mesh);bpy.context.scene.collection.objects.link(temp)
data=bpy.data.armatures.new('DogSkeleton');arm=bpy.data.objects.new('DogSkeleton',data);bpy.context.scene.collection.objects.link(arm);bpy.context.view_layer.objects.active=arm;arm.select_set(True);o.select_set(False);bpy.ops.object.mode_set(mode='EDIT')
for b in bones:
 eb=data.edit_bones.new(b['name']);eb.head=b['head'];eb.tail=b['tail']
 if b['parent']:eb.parent=data.edit_bones[b['parent']];eb.use_connect=(eb.head-eb.parent.tail).length<1e-6
bpy.ops.object.mode_set(mode='OBJECT');bpy.ops.object.select_all(action='DESELECT');temp.select_set(True);arm.select_set(True);bpy.context.view_layer.objects.active=arm;bpy.ops.object.parent_set(type='ARMATURE_AUTO')
names=[b['name'] for b in bones];w=np.zeros((len(first),len(bones)));groups={g.index:names.index(g.name) for g in temp.vertex_groups if g.name in names}
for v in mesh.vertices:
 for g in v.groups:
  if g.group in groups:w[v.index,groups[g.group]]=g.weight
assert np.all(w.sum(1)>1e-8),'Automatic binding left unweighted vertices; do not fabricate success.'
raw=w.copy();keep=np.argsort(w,axis=1)[:,-4:];w4=np.zeros_like(w);np.put_along_axis(w4,keep,np.take_along_axis(w,keep,axis=1),axis=1);w4/=w4.sum(1,keepdims=True);w=w4[inv]
for j,n in enumerate(names):
 g=o.vertex_groups.new(name=n)
 for i in np.flatnonzero(w[:,j]>0):g.add([int(i)],float(w[i,j]),'REPLACE')
mod=o.modifiers.new('Dog skeletal skin','ARMATURE');mod.object=arm;o.parent=arm
if o.data.has_custom_normals:o.data.normals_split_custom_set(np.zeros((len(o.data.loops),3)).tolist())
bpy.data.objects.remove(temp,do_unlink=True)
heads=np.array([b['head'] for b in bones]);tails=np.array([b['tail'] for b in bones]);parents=np.array([-1 if b['parent'] is None else names.index(b['parent']) for b in bones]);rest=np.array([data.bones[n].matrix_local for n in names]);arm.show_in_front=True;data.display_type='OCTAHEDRAL'
np.savez_compressed(OUT/'binding.npz',vertices=x,faces=faces,weights=w,heads=heads,tails=tails,parents=parents,rest=rest,names=np.array(names),unique_first=first,inverse=inv)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'dog-bind.blend'))
(OUT/'binding-review.json').write_text(json.dumps(dict(bones=len(bones),vertices=len(x),triangles=len(faces),unique_vertices=len(first),unweighted_vertices=int((w.sum(1)<.99).sum()),max_influences=int((w>0).sum(1).max()),weight_sum_max_error=float(abs(w.sum(1)-1).max()),top_four_discarded_mass_p95=float(np.percentile(raw.sum(1)-np.take_along_axis(raw,keep,axis=1).sum(1),95)),method='Blender bone heat on welded rest mesh; no motion used to choose weights',status='bound_needs_pose_review'),indent=2)+'\n')
print('BOUND',len(bones),len(x),flush=True)
