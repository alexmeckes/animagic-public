from pathlib import Path
import sys,json
import numpy as np,bpy
from mathutils import Matrix,Vector
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/raccoon_actionmesh_landmarks';OUT.mkdir(exist_ok=True)
v=np.load(ROOT/'experiments/out/raccoon_actionmesh/output/deformations_vertices.npy');f=np.load(ROOT/'experiments/out/raccoon_actionmesh/output/deformations_faces.npy')
reset_scene();setup_world((.55,.6,.68));setup_render(900,16);add_lights();s=bpy.context.scene;s.render.resolution_y=900
mesh=bpy.data.meshes.new('Recovered');mesh.from_pydata(v[0].tolist(),[],f.tolist());mesh.update();o=bpy.data.objects.new('Recovered',mesh);s.collection.objects.link(o)
m=bpy.data.materials.new('Clay');m.diffuse_color=(.12,.34,.6,1);o.data.materials.append(m)
for poly in mesh.polygons:poly.use_smooth=True
camdata=bpy.data.cameras.new('Calibrated');camdata.type='ORTHO';camdata.ortho_scale=2.2;cam=bpy.data.objects.new('Calibrated',camdata);s.collection.objects.link(cam);s.camera=cam
views={'plus_x':([0,1,0],[0,0,1],[1,0,0]),'minus_x':([0,-1,0],[0,0,1],[-1,0,0]),'front':([1,0,0],[0,0,1],[0,-1,0]),'top':([1,0,0],[0,1,0],[0,0,1])};records={}
for name,(right,up,back) in views.items():
 M=np.eye(4);M[:3,:3]=np.array([right,up,back]).T;M[:3,3]=np.array(back)*4;cam.matrix_world=Matrix(M.tolist());s.render.filepath=str(OUT/f'{name}.png');bpy.ops.render.render(write_still=True)
 records[name]=dict(camera=M.tolist(),right=right,up=up,scale=2.2,size=900,center=[0,0,0],mapping='pixel_u=450+dot(point,right)*900/2.2; pixel_v=450-dot(point,up)*900/2.2')
(OUT/'cameras.json').write_text(json.dumps(records,indent=2)+'\n')
r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');mapping=json.loads((ROOT/'experiments/out/raccoon_mocap_walk/joint-semantics.json').read_text())['mapping'];(OUT/'target-anatomy.json').write_text(json.dumps([dict(index=j,bone=n,semantic=mapping[n],parent=int(r.parents[j]),target_head=r.heads[j].tolist()) for j,n in enumerate(r.bone_names)],indent=2)+'\n')
