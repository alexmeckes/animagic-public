from pathlib import Path
import sys,json,bpy,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'animagic/blender')]
from _common import reset_scene,import_glb,mesh_objects
reset_scene();objs=import_glb(ROOT/'runs/raccoon-fresh/rig/rigged.glb')
for o in mesh_objects(objs):
 print('MESH',o.name,len(o.data.vertices),len(o.data.polygons),[u.name for u in o.data.uv_layers])
 for m in o.data.materials:
  print('MAT',m.name)
  for n in m.node_tree.nodes:
   if n.type=='TEX_IMAGE':print('IMAGE',n.name,n.image.name,list(n.image.size),n.image.colorspace_settings.name)
