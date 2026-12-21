"""Render the actual exported skin and project its actual bones for an x-ray overlay."""
from pathlib import Path
import sys, json, hashlib, argparse
import bpy, numpy as np
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'animagic/blender')]
from _common import setup_world, setup_render, add_lights

args = argparse.ArgumentParser()
args.add_argument('--fit', default='converged')
args.add_argument('--quick', action='store_true')
opt = args.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
BASE = ROOT / 'experiments/out/dog_actionmesh_hurdle_landing_rig'
FIT = BASE / opt.fit
OUT = FIT / ('quick' if opt.quick else 'preview')
OUT.mkdir(exist_ok=True)
asset = FIT / 'dog-skintokens-hurdle.glb'
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.fps = 24
s.render.fps_base = 1
bpy.ops.import_scene.gltf(filepath=str(asset))
arm = next(o for o in s.objects if o.type == 'ARMATURE')
obj = next(o for o in s.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' for m in o.modifiers))
assert obj.data.shape_keys is None
setup_world((.16, .20, .27))
setup_render(900, 16)
s.render.resolution_y = 680
add_lights()
expected = np.load(FIT / 'export-reference24.npy')
target = np.load(FIT / 'evaluated.npz')['target']
kd = KDTree(len(expected[0]))
for i, p in enumerate(expected[0]): kd.insert(p, i)
kd.balance()
rest = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
match = [kd.find(p) for p in rest]
assert max(x[2] for x in match) < 1e-5
index = np.array([x[1] for x in match])
np.save(FIT / 'reimport-index.npy', index)
reference = obj.copy()
reference.data = obj.data.copy()
reference.parent = None
reference.matrix_world = Matrix.Identity(4)
reference.modifiers.clear()
s.collection.objects.link(reference)
reference.name = 'Unchanged repaired dense comparison'
reference.hide_render = True
lo = np.minimum(target.min((0, 1)), expected.min((0, 1)))
hi = np.maximum(target.max((0, 1)), expected.max((0, 1)))
center = Vector(((lo + hi) / 2).tolist())
extent = float(max(hi - lo))
cd = bpy.data.cameras.new('Review camera')
cd.type = 'ORTHO'
cd.ortho_scale = extent * 1.27
camera = bpy.data.objects.new('Review camera', cd)
s.collection.objects.link(camera)
s.camera = camera
projections, errors = {}, []
for view, direction in [('quarter', (1, -.45, .25)), ('opposite', (-1, -.45, .25))]:
    back = Vector(direction).normalized()
    camera.location = center + back * extent * 4
    camera.rotation_euler = (-back).to_track_quat('-Z', 'Y').to_euler()
    projections[view] = {}
    samples = [0, 32, 48, 64, 80, 84, 88, 120] if opt.quick else (range(121) if view == 'quarter' else range(0, 121, 4))
    for name in ['skin', 'dense']: (OUT / f'{name}-{view}').mkdir(exist_ok=True)
    for i in samples:
        s.frame_set(i)
        obj.hide_render = False
        reference.hide_render = True
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        ev = obj.evaluated_get(dg)
        mesh = ev.to_mesh()
        coords = np.array([ev.matrix_world @ p.co for p in mesh.vertices])
        ev.to_mesh_clear()
        assert np.isfinite(coords).all()
        errors.append(float(np.linalg.norm(coords - expected[i, index], axis=1).max()))
        bones = []
        # Head/tail endpoints come from the same evaluated armature that drives the skin.
        for pb in arm.pose.bones:
            points = []
            for point in [pb.head, pb.tail]:
                q = world_to_camera_view(s, camera, arm.matrix_world @ point)
                points.append([float(q.x) * 900, (1 - float(q.y)) * 680])
            bones.append(dict(name=pb.name, parent=pb.parent.name if pb.parent else None, endpoints=points))
        projections[view][str(i)] = bones
        s.render.filepath = str(OUT / f'skin-{view}' / f'{i:04}.png')
        bpy.ops.render.render(write_still=True)
        if i % 4 == 0:
            obj.hide_render = True
            reference.hide_render = False
            reference.data.vertices.foreach_set('co', target[i // 4, index].astype(np.float32).ravel())
            reference.data.update()
            s.render.filepath = str(OUT / f'dense-{view}' / f'{i:04}.png')
            bpy.ops.render.render(write_still=True)
(OUT / 'skeleton-projections.json').write_text(json.dumps(projections) + '\n')
(OUT / 'render-audit.json').write_text(json.dumps(dict(
    asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
    method='Reimported GLB skin; actual animated bone head/tail projections for x-ray overlay',
    camera_center=list(center), camera_scale=cd.ortho_scale, fps=24,
    maximum_subframe_error=max(errors), samples_per_view={k: len(v) for k, v in projections.items()},
    bones=len(arm.pose.bones), morph_targets=0,
    limits='Linear native animation interpolation; no extra recovered poses or contact qualification'
), indent=2) + '\n')
print('SKELETAL_RENDER_COMPLETE', max(errors), flush=True)
