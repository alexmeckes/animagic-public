"""Render the actual chosen export from fixed cameras; never modify/export motion."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'animagic'/'blender'))
import bpy
from mathutils import Vector
import numpy as np
from _common import (add_camera, add_lights, build_camera, camera_params, import_glb, make_parser,
                     render_animation_mp4, reset_scene, script_args, setup_render, setup_world)
from animagic import vcache

p = make_parser('Review chosen export')
p.add_argument('--input', required=True)
p.add_argument('--cache', required=True)
p.add_argument('--cameras', required=True)
p.add_argument('--view', required=True)
p.add_argument('--out', required=True)
p.add_argument('--floor', type=float, required=True)
p.add_argument('--fixed-camera', help='Reuse exact review camera parameters for before/after comparisons')
p.add_argument('--first-frame', type=int, default=1, help='Use zero for exported loops that start at time zero')
p.add_argument('--drop-closure', action='store_true', help='Omit a verified duplicate loop closure sample from playback')
p.add_argument('--sample-frames', type=int, nargs='+', help='Render only these one-based frames as PNGs')
a = p.parse_args(script_args())
cache = vcache.load(a.cache)
v = vcache.to_zup(cache['verts'], cache['up'])
fps = round(cache['fps'])
if a.drop_closure:
    if len(v)<3 or not np.allclose(v[0],v[-1],atol=1e-5,rtol=0):
        raise ValueError('Cannot drop a nonmatching closure frame')
    v=v[:-1]
reset_scene()
scene = bpy.context.scene
scene.render.fps = fps
scene.render.fps_base = 1.
if a.input.endswith('.abc'):
    bpy.ops.wm.alembic_import(filepath=str(Path(a.input).resolve()), set_frame_range=True)
else:
    import_glb(a.input)
setup_world()
add_lights()
setup_render(size=512, samples=8)
scene.render.resolution_x, scene.render.resolution_y = 512, 288
points = v[::2, ::3].reshape(-1, 3)
center = Vector(((points.min(0)+points.max(0))/2).tolist())
params = json.loads(Path(a.cameras).read_text())['cameras'][a.view]
direction = Vector(np.asarray(params['matrix_world'])[:3, 2].tolist())
cam = (build_camera(json.loads(Path(a.fixed_camera).read_text())) if a.fixed_camera else
       add_camera(center, direction, float(np.linalg.norm(np.ptp(points, axis=0))), points=points, margin=1.15))
# Floor belongs only to this review scene, never to the animation artifact.
scene.frame_set(a.first_frame)
diag = float(np.linalg.norm(np.ptp(points, axis=0)))
bpy.ops.mesh.primitive_plane_add(size=diag*4, location=(center.x, center.y, a.floor))
floor = bpy.context.object
floor.name = 'ReviewGround'
material = bpy.data.materials.new('ReviewGround')
material.diffuse_color = (.18, .22, .27, 1.)
floor.data.materials.append(material)
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.with_suffix('.camera.json').write_text(json.dumps(camera_params(cam), indent=2))
if a.sample_frames:
    for frame in a.sample_frames:
        if not a.first_frame <= frame < a.first_frame+len(v):
            raise ValueError('Sample frame outside exported motion')
        scene.frame_set(frame)
        scene.render.image_settings.file_format = 'PNG'
        scene.render.filepath = str(out.with_name(f'{out.stem}_{frame:03}.png'))
        bpy.ops.render.render(write_still=True)
else:
    render_animation_mp4(str(out), a.first_frame, a.first_frame+len(v)-1, fps, size=None)
print('ANIMAGIC_RESULT:'+json.dumps({'ok': True, 'preview': str(out), 'camera_follows_root': False,
                                    'actual_export': a.input, 'frames': len(v), 'fps': fps}))
