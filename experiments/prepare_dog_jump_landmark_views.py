"""Calibrated orthographic first-pose views for explicit original/recovered registration."""
from pathlib import Path
import sys,json
import numpy as np,bpy
from mathutils import Matrix
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,setup_world,setup_render,add_lights
OUT=ROOT/'experiments/out/dog_actionmesh_jump';source='source' in sys.argv
if source:v=np.load(OUT/'output/deformations_vertices.npy')[0];f=np.load(OUT/'output/deformations_faces.npy');tag='recovered'
else:d=np.load(OUT/'original-mesh.npz');v=d['vertices'];f=d['faces'];tag='target'
folder=OUT/f'{tag}-landmark-views';folder.mkdir(exist_ok=True);center=(v.min(0)+v.max(0))/2;scale=float(np.ptp(v,axis=0).max()*1.15)
reset_scene();setup_world((.55,.6,.68));setup_render(900,16);add_lights();s=bpy.context.scene;s.render.resolution_y=900;mesh=bpy.data.meshes.new(tag);mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update();o=bpy.data.objects.new(tag,mesh);s.collection.objects.link(o);m=bpy.data.materials.new('Blue');m.diffuse_color=(.12,.34,.6,1);m.use_nodes=True;m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=m.diffuse_color;o.data.materials.append(m)
for p in mesh.polygons:p.use_smooth=True
cd=bpy.data.cameras.new('Calibrated');cd.type='ORTHO';cd.ortho_scale=scale;cam=bpy.data.objects.new('Calibrated',cd);s.collection.objects.link(cam);s.camera=cam;records={}
for name,(right,up,back) in {'plus_x':([0,1,0],[0,0,1],[1,0,0]),'minus_x':([0,-1,0],[0,0,1],[-1,0,0]),'front':([1,0,0],[0,0,1],[0,-1,0]),'top':([1,0,0],[0,1,0],[0,0,1])}.items():
 M=np.eye(4);M[:3,:3]=np.array([right,up,back]).T;M[:3,3]=center+np.array(back)*scale*4;cam.matrix_world=Matrix(M.tolist());s.render.filepath=str(folder/f'{name}.png');bpy.ops.render.render(write_still=True);records[name]=dict(right=right,up=up,center=center.tolist(),scale=scale,size=900)
(folder/'cameras.json').write_text(json.dumps(records,indent=2)+'\n')
