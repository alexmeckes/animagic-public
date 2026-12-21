"""Transfer original albedo/material to unchanged ActionMesh via aligned donor surface."""
from pathlib import Path
import sys,json,time
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/raccoon_actionmesh_materials';RAW=ROOT/'experiments/out/raccoon_actionmesh';start=time.time()
reset_scene();objs=import_glb(ROOT/'runs/raccoon-fresh/rig/rigged.glb');donor=mesh_objects(objs)[0];r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');warped=np.load(OUT/'donor-warped.npy')
kd=KDTree(len(r.verts_arm))
for i,p in enumerate(r.verts_arm):kd.insert(p,i)
kd.balance();rest=np.array([donor.matrix_world @ x.co for x in donor.data.vertices]);matches=[kd.find(x) for x in rest];assert max(x[2] for x in matches)<1e-5;dv=warped[np.array([x[1] for x in matches])]
donor.data.calc_loop_triangles();dt=np.array([t.vertices[:] for t in donor.data.loop_triangles]);duv=np.array([[donor.data.uv_layers.active.data[l].uv[:] for l in t.loops] for t in donor.data.loop_triangles]);bvh=BVHTree.FromPolygons([Vector(p) for p in dv],dt.tolist(),all_triangles=True)
material=donor.data.materials[0].copy();tex=next(n for n in material.node_tree.nodes if n.type=='TEX_IMAGE');orig=tex.image;W,H=orig.size;pixels=np.empty(W*H*4,np.float32);orig.pixels.foreach_get(pixels);pixels=pixels.reshape(H,W,4)
for o in objs:
 if o.name in bpy.data.objects:bpy.data.objects.remove(o,do_unlink=True)
bpy.ops.wm.open_mainfile(filepath=str(RAW/'raccoon-actionmesh.blend'));o=next(x for x in bpy.data.objects if x.type=='MESH');mesh=o.data
# Material/image survived open_mainfile only through explicit data arrays above; import donor material again.
newobjs=import_glb(ROOT/'runs/raccoon-fresh/rig/rigged.glb');newdonor=mesh_objects(newobjs)[0];material=newdonor.data.materials[0].copy();tex=next(n for n in material.node_tree.nodes if n.type=='TEX_IMAGE')
for x in newobjs:
 if x.name in bpy.data.objects:bpy.data.objects.remove(x,do_unlink=True)
bpy.context.view_layer.objects.active=o;bpy.ops.object.select_all(action='DESELECT');o.select_set(True)
uv=mesh.uv_layers.new(name='TransferredUV');mesh.uv_layers.active=uv
bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.smart_project(angle_limit=np.deg2rad(66),island_margin=.006);bpy.ops.object.mode_set(mode='OBJECT')
uv=mesh.uv_layers.get('TransferredUV')  # reacquire after edit-mode rebuild
N=2048;atlas=np.zeros((N,N,4),np.float32);mask=np.zeros((N,N),bool);distances=[];mesh.calc_loop_triangles();source=np.load(RAW/'output/deformations_vertices.npy')[0]
for ti,t in enumerate(mesh.loop_triangles):
 u=np.array([uv.data[l].uv[:] for l in t.loops])*N;low=np.maximum(np.floor(u.min(0)).astype(int),0);high=np.minimum(np.ceil(u.max(0)).astype(int),N-1)
 if np.any(high<low):continue
 xx,yy=np.meshgrid(np.arange(low[0],high[0]+1),np.arange(low[1],high[1]+1));xy=np.stack([xx.ravel()+.5,yy.ravel()+.5],axis=1);M=np.stack([u[1]-u[0],u[2]-u[0]],axis=1)
 if abs(np.linalg.det(M))<1e-10:continue
 bc=(xy-u[0])@np.linalg.inv(M).T;bary=np.column_stack([1-bc.sum(1),bc]);inside=(bary>=-1e-7).all(1);bary=bary[inside];X=xx.ravel()[inside];Y=yy.ravel()[inside]
 if not len(X):continue
 pts=bary@source[list(t.vertices)];hits=[bvh.find_nearest(Vector(p)) for p in pts];loc=np.array([h[0][:] for h in hits]);fid=np.array([h[2] for h in hits]);distances.extend(h[3] for h in hits)
 a=dv[dt[fid,0]];e0=dv[dt[fid,1]]-a;e1=dv[dt[fid,2]]-a;d=loc-a;aa=(e0*e0).sum(1);ab=(e0*e1).sum(1);bb=(e1*e1).sum(1);da=(d*e0).sum(1);db=(d*e1).sum(1);den=np.maximum(aa*bb-ab*ab,1e-20);b1=(bb*da-ab*db)/den;b2=(aa*db-ab*da)/den;b0=1-b1-b2
 tuv=np.einsum('ni,nij->nj',np.stack([b0,b1,b2],axis=1),duv[fid]);tx=np.mod(tuv[:,0],1)*(W-1);ty=np.mod(tuv[:,1],1)*(H-1);x0=np.floor(tx).astype(int);y0=np.floor(ty).astype(int);x1=np.minimum(x0+1,W-1);y1=np.minimum(y0+1,H-1);fx=(tx-x0)[:,None];fy=(ty-y0)[:,None]
 color=(1-fy)*((1-fx)*pixels[y0,x0]+fx*pixels[y0,x1])+fy*((1-fx)*pixels[y1,x0]+fx*pixels[y1,x1]);color[:,3]=1;atlas[Y,X]=color;mask[Y,X]=True
 if ti%5000==0:print('TEXTURE',ti,'/',len(mesh.loop_triangles),flush=True)
# Padding uses adjacent occupied texels; leave UV layout and recovered geometry unchanged.
original_mask=mask.copy()
for _ in range(12):
 total=np.zeros_like(atlas);count=np.zeros((N,N),np.float32)
 for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
  valid=np.roll(mask,(dy,dx),(0,1));valid[0 if dy==1 else -1,:]=False if dy else valid[0 if dy==1 else -1,:]
  if dx:valid[:,0 if dx==1 else -1]=False
  total+=np.roll(atlas,(dy,dx),(0,1))*valid[:,:,None];count+=valid
 fill=(~mask)&(count>0);atlas[fill]=total[fill]/count[fill,None];mask|=fill
atlas[:,:,3]=1
img=bpy.data.images.new('Raccoon transferred albedo',width=N,height=N,alpha=True);img.colorspace_settings.name='sRGB';img.pixels.foreach_set(atlas.ravel());img.filepath_raw=str(OUT/'raccoon-albedo.png');img.file_format='PNG';img.save();img.pack();tex.image=img;mesh.materials.clear();mesh.materials.append(material)
for p in mesh.polygons:p.material_index=0
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'raccoon-actionmesh-textured.blend'))
bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o
bpy.ops.export_scene.gltf(filepath=str(OUT/'raccoon-actionmesh-textured.glb'),export_format='GLB',use_selection=True,export_animations=True,export_morph=True,export_morph_normal=False,export_morph_tangent=False,export_normals=False,export_frame_range=True,export_force_sampling=True,export_anim_slide_to_zero=True)
(OUT/'texture-audit.json').write_text(json.dumps(dict(atlas_size=N,texture_coverage=float(original_mask.mean()),mapped_texels=len(distances),donor_distance_p50=float(np.percentile(distances,50)),donor_distance_p95=float(np.percentile(distances,95)),donor_distance_max=float(np.max(distances)),elapsed_seconds=time.time()-start,method='Landmark-aligned temporary donor mesh; nearest-triangle original-UV albedo sampling into new smart-project UV atlas; original material scalar properties retained',motion='Original ActionMesh shape keys unchanged; no original skeleton on this output',limits='Texture registration is approximate because recovered shape differs. No new image/video generation or GPU service.'),indent=2)+'\n')
