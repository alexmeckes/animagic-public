"""Inspect actual returned body geometry without retargeting or pose corrections."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'animagic/blender'))
from _common import reset_scene, import_glb, setup_render, add_lights, add_camera

OUT = ROOT / 'experiments/out/independent_human_recovery'
cases = sys.argv[sys.argv.index('--') + 1:]
audit = []
for case in cases:
    d = OUT / case
    reset_scene()
    objects = import_glb(str(d / 'model.glb'))
    meshes = [o for o in objects if o.type == 'MESH']
    body = max(meshes, key=lambda o: len(o.data.vertices))
    for o in meshes:
        o.hide_render = o != body
    pts = np.array([body.matrix_world @ v.co for v in body.data.vertices])
    assert np.isfinite(pts).all()
    mat = bpy.data.materials.new('Neutral inspection body')
    mat.diffuse_color = (.45, .65, .78, 1)
    body.data.materials.clear()
    body.data.materials.append(mat)
    for poly in body.data.polygons:
        poly.use_smooth = True
    setup_render(640, 8)
    sc = bpy.context.scene
    sc.render.resolution_y = 360
    add_lights()
    center = Vector(((pts.min(0) + pts.max(0)) / 2).tolist())
    cameras = {}
    for view, direction in [('source', (0, -1, 0)), ('side', (1, 0, 0))]:
        cam = add_camera(center, Vector(direction), float(np.linalg.norm(np.ptp(pts, axis=0))), points=pts, margin=1.12)
        sc.camera = cam
        sc.render.filepath = str(d / f'{view}.png')
        bpy.ops.render.render(write_still=True)
        cameras[view] = np.array(cam.matrix_world).tolist()
    body.data.calc_loop_triangles()
    audit.append(dict(case=case, mesh_sha256=hashlib.sha256((d/'model.glb').read_bytes()).hexdigest(), vertices=len(body.data.vertices), triangles=len(body.data.loop_triangles), bounds=[pts.min(0).tolist(),pts.max(0).tolist()], cameras=cameras))
    bpy.ops.wm.save_as_mainfile(filepath=str(d / 'inspection.blend'))
(OUT / 'render-audit.json').write_text(json.dumps(dict(cases=audit, scope='Provider body mesh, neutral material; keypoint-marker objects hidden. Standard glTF import axes, no body rotation or pose repair. Camera framing independently fits each pose; no floor/world-motion or projection-match claim.'), indent=2)+'\n')
