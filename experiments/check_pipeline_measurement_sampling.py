"""Blender integration fixture: key poses clear, exported between-key poses cross."""
from pathlib import Path
import sys
import json
import numpy as np
import bpy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'animagic/blender'))
sys.path.insert(0, str(ROOT))
from _common import reset_scene
OUT = ROOT/'experiments/out/pipeline_measurement_gates/subframe-fixture'
OUT.mkdir(parents=True, exist_ok=True)
reset_scene()
scene = bpy.context.scene
scene.render.fps = 24
# The moving vertical triangle passes through the fixed horizontal triangle only
# between stored keys. Distinct rest identities avoid adjacency exclusions.
for name, verts in [('body', [(-1,-1,0), (1,-1,0), (0,1,0)]),
                    ('hand', [(0,-.5,-.5), (0,.5,-.5), (0,0,.5)])]:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], [(0,1,2)])
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    if name == 'hand':
        for f in range(1, 5):
            obj.location.x = -2 if f % 2 else 2
            obj.keyframe_insert(data_path='location', frame=f)
scene.frame_start, scene.frame_end = 1, 4
bpy.ops.export_scene.gltf(filepath=str(OUT/'fixture.glb'), export_format='GLB',
                          export_animations=True, export_force_sampling=True, export_frame_range=True)
print('Fixture exported', flush=True)
