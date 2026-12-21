"""Run the retrieved R-DMesh mesh-import functions in local Blender, without models."""
import ast
import json
from pathlib import Path
import sys

import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / 'experiments/out/salvage_goofy_fall_rdmesh/conditioning_audit'
source = out / 'remote_render.py'
# Execute unchanged function bodies; avoid importing torch, which these functions
# do not use. Blender's bundled Python supplies the actual glTF import/evaluation.
names = {'clear_scene', 'import_model', 'get_mesh_vertices', 'get_mesh_faces'}
tree = ast.parse(source.read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
assert {n.name for n in functions} == names
import os
scope = {'bpy': bpy, 'np': np, 'os': os}
exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), scope)
bpy.ops.wm.read_factory_settings(use_empty=True)
objects = scope['import_model'](str(out / 'mesh_sent.glb'), frame_idx=0)
vertices, faces, offset = [], [], 0
for obj in objects:
    v = scope['get_mesh_vertices'](obj)
    f = np.asarray(scope['get_mesh_faces'](obj), dtype=np.int32)
    vertices.append(v)
    faces.append(f + offset)
    offset += len(v)
np.savez_compressed(out / 'imported_mesh.npz', vertices=np.concatenate(vertices), faces=np.concatenate(faces))
(out / 'import_execution.json').write_text(json.dumps({
    'blender': bpy.app.version_string,
    'source': str(source),
    'functions': sorted(names),
    'scope': 'Unchanged retrieved upstream import bodies, local Blender; no neural imports or inference. Remote Blender version differs; prior raw-basis audit independently checks remote geometry.',
}, indent=2) + '\n')
