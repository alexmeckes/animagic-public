"""Check the bone-only GLB at native and intervening timestamps in Blender."""
from pathlib import Path
import json, hashlib, struct, sys
import bpy, numpy as np
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / 'experiments/out/dog_actionmesh_hurdle_landing_rig' / (sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'converged')
asset = FIT / 'dog-skintokens-hurdle.glb'
expected = np.load(FIT / 'export-reference24.npy')
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.fps = 24
s.render.fps_base = 1
bpy.ops.import_scene.gltf(filepath=str(asset))
arms = [o for o in s.objects if o.type == 'ARMATURE']
helpers = {b.custom_shape for a in arms for b in a.pose.bones if b.custom_shape}
meshes = [o for o in s.objects if o.type == 'MESH' and o not in helpers]
assert len(arms) == 1 and len(meshes) == 1
obj, arm = meshes[0], arms[0]
assert obj.data.shape_keys is None and any(m.type == 'ARMATURE' for m in obj.modifiers)

def coords(i):
    s.frame_set(i)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    points = np.array([ev.matrix_world @ p.co for p in mesh.vertices])
    ev.to_mesh_clear()
    return points

kd = KDTree(len(expected[0]))
for i, p in enumerate(expected[0]): kd.insert(p, i)
kd.balance()
matches = [kd.find(p) for p in coords(0)]
assert max(p[2] for p in matches) < 1e-5
index = np.array([p[1] for p in matches])
errors, lengths = [], []
for i in range(121):
    points = coords(i)
    assert np.isfinite(points).all()
    errors.append(float(np.linalg.norm(points - expected[i, index], axis=1).max()))
    lengths.append([float((p.tail - p.head).length) for p in arm.pose.bones])
b = asset.read_bytes()
n = struct.unpack_from('<I', b, 12)[0]
j = json.loads(b[20:20 + n])
duration = max(j['accessors'][sampler['input']]['max'][0] for a in j['animations'] for sampler in a['samplers'])
assert len(j['skins']) == 1 and len(j['skins'][0]['joints']) == 31
assert not any(p.get('targets') for mesh in j['meshes'] for p in mesh['primitives'])
variation = float(np.ptp(lengths, axis=0).max())
report = dict(passed=max(errors) < 1e-4 and abs(duration - 5) < 1e-6 and variation < 1e-5,
    method='Actual GLB reimport at 31 native keys and 90 intervening timestamps, including time zero',
    maximum_vertex_error=max(errors), native_maximum=max(errors[::4]),
    per_frame_max_error=errors, frames=121, fps=24, duration_seconds=duration,
    skins=1, bones=31, morph_targets=0, animations=len(j['animations']),
    max_bone_length_variation=variation, glb_sha256=hashlib.sha256(b).hexdigest(),
    limits='Serialization and subframe check; separate from surface fit, contacts, collisions or game readiness')
(FIT / 'roundtrip.json').write_text(json.dumps(report, indent=2) + '\n')
np.save(FIT / 'reimport-index.npy', index)
print(json.dumps({k: v for k, v in report.items() if k != 'per_frame_max_error'}, indent=2))
assert report['passed']
