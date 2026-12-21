"""Freeze a five-pose anatomical fit and render calibrated annotation views."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,bpy
from mathutils import Matrix
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'animagic/blender')]
from animagic.rig import load_rig
from _common import reset_scene,setup_world,setup_render,add_lights
P=R/'experiments/out/dog_turn_hop_structure';P.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rig=R/'experiments/out/dog_actionmesh_hurdle_landing_rig/rig_data.npz';r=load_rig(rig)
raw=R/'experiments/out/dog_actionmesh_turn_hop';spatial=R/'experiments/out/dog_turn_hop_latent_shapes'
for name,target in [('source_frames',raw/'input'),('source.mp4',raw/'source.mp4'),('spatial',spatial),('previous',R/'experiments/out/dog_turn_hop_motion_seed'),('rig_data.npz',rig)]: (P/name).symlink_to(target)
files=[rig,raw/'source.mp4',raw/'workflow-review.json',spatial/'workflow-review.json',R/'experiments/out/dog_turn_hop_motion_seed/workflow-review.json',R/'experiments/out/dog_actionmesh/skintokens/raw_transfer.glb']
files += [spatial/f'independent/{i:04d}.npz' for i in [0,15,16,17,18,19]]
protocol=dict(hypothesis='Fixed-length anatomical skeleton fitted to explicitly reviewed named landmarks and independent shapes can recover the turn/jump without unrestricted vertex prediction.',frames=list(range(15,20)),path='Novel-motion video reconstruction; existing SkinTokens rig, no new GPU inference.',frozen_inputs={str(p.relative_to(R)):sha(p) for p in files},representation='Five-pose skeletal feasibility test on original textured mesh; no claim of full animation or game readiness.',budget='One landmark/camera setup, one bounded pose optimization (root/body then joint fit), no parameter sweep. Inspect all poses in source and opposing views.',limits=['Agent-applied landmarks are annotations, not a validated automatic landmark detector.','Independent shapes are noisy inferred evidence; invisible limbs stay unknown.','Existing skin and rig failures remain; joint constraints do not prove skin quality.','No new source, StageI, StageII, SkinTokens or external judgment calls.'],review_required=['body turn','front paw tuck','landing crouch','each paw shape','bone lengths','source reprojection','unknown landmark coverage'])
(P/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
a=np.load(raw/'output/deformations_vertices.npy')[0]
scale=float(np.ptp(a,axis=0)[1]/np.ptp(r.verts_world,axis=0)[1]);offset=(a.min(0)+a.max(0))/2-scale*(r.verts_world.min(0)+r.verts_world.max(0))/2
(P/'registration.json').write_text(json.dumps(dict(scale=scale,offset=offset.tolist(),method='Single uniform scale from opening body length and bbox-center translation; initialization only, source axes preserved. No anisotropic scale or pose-specific resizing.'),indent=2)+'\n')
np.savez(P/'rest.npz',vertices=r.verts_world*scale+offset,faces=r.faces,heads=r.heads*scale+offset,tails=r.tails*scale+offset,weights=r.weights,parents=r.parents,names=np.array(r.bone_names))
reset_scene();setup_world((.58,.63,.70));setup_render(800,16);s=bpy.context.scene;s.render.resolution_y=800;add_lights()
center=np.array([0.,0.,0.]);span=2.4
cd=bpy.data.cameras.new('Annotation camera');cd.type='ORTHO';cd.ortho_scale=span;cam=bpy.data.objects.new('Annotation camera',cd);s.collection.objects.link(cam);s.camera=cam
mat=bpy.data.materials.new('Evidence clay');mat.use_nodes=True;mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.12,.34,.6,1)
cameras={}
for name,(right,up,back) in {'side':([0,1,0],[0,0,1],[1,0,0]),'front':([1,0,0],[0,0,1],[0,-1,0]),'top':([1,0,0],[0,1,0],[0,0,1])}.items():
 M=np.eye(4);M[:3,:3]=np.array([right,up,back]).T;M[:3,3]=center+np.array(back)*5;cam.matrix_world=Matrix(M.tolist());cameras[name]=dict(right=right,up=up,center=center.tolist(),scale=span,size=800)
 for frame in [-1,0,15,16,17,18,19]:
  if frame==-1:v=r.verts_world*scale+offset;f=r.faces;tag='rest'
  else:
   z=np.load(spatial/f'independent/{frame:04d}.npz');v=z['vertices'];f=z['faces'];ids,inv=np.unique(f,return_inverse=True);v=v[ids];f=inv.reshape(-1,3);tag=f'{frame:04d}'
  mesh=bpy.data.meshes.new(tag);mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update();o=bpy.data.objects.new(tag,mesh);s.collection.objects.link(o);mesh.materials.append(mat)
  for poly in mesh.polygons:poly.use_smooth=True
  out=P/'evidence'/tag;out.mkdir(exist_ok=True,parents=True);s.render.filepath=str(out/f'{name}.png');bpy.ops.render.render(write_still=True);bpy.data.objects.remove(o,do_unlink=True);bpy.data.meshes.remove(mesh)
(P/'evidence/cameras.json').write_text(json.dumps(cameras,indent=2)+'\n')
