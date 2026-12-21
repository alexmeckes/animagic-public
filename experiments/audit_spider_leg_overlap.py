"""Sampled triangle crossings between all eight SkinTokens leg surface regions."""
from pathlib import Path
import os, sys, json
import numpy as np
from mathutils.bvhtree import BVHTree
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig
P = Path(os.environ.get('ANIMAGIC_SPIDER_CASE', str(ROOT / 'experiments/out/spider_walk_v2/game-walk/smooth')))
r = load_rig(P / 'skintokens/calibrated/reimported-rig.npz')
roots = [27,31,35,39,11,15,19,23]
mass = np.stack([r.weights[:, [r.bone_names.index(f'bone_{n+k}') for k in range(4)]].sum(1) for n in roots], -1)
face_mass = mass[r.faces].mean(1)
owner = face_mass.argmax(1)
regions = [np.flatnonzero((owner == i) & (face_mass.max(1) > .5)) for i in range(8)]
np.savez_compressed(P / 'leg-regions.npz', face_owner=owner, face_mass=face_mass, vertex_mass=mass)
v = np.load(P / 'fit/reference120.npy')
method = 'Blender evaluated skeletal curves; export parity checked separately.'
if os.environ.get('ANIMAGIC_COLLISION_ENGINE') == '1':
    from mathutils.kdtree import KDTree
    meta = json.loads((P / 'godot_check/vertices.bin.json').read_text())
    rest = np.fromfile(P / 'godot_check/vertices.bin.rest.bin', np.float32).reshape(-1, 3)
    tree = KDTree(len(rest))
    for i, point in enumerate(rest): tree.insert(point, i)
    tree.balance()
    nearest = [tree.find(point) for point in r.verts_world]
    ix = np.array([item[1] for item in nearest])
    assert max(item[2] for item in nearest) < 1e-5
    v = np.fromfile(P / 'godot_check/vertices.bin', np.float32).reshape(meta['frames'], meta['vertices'], 3)[:, ix]
    method = 'Actual Godot imported skin, mapped by bind-space vertices.'
_, inv = np.unique(np.round(r.verts_world, 6), axis=0, return_inverse=True)
groups = [set(x) for x in inv[r.faces]]
rows = []
for frame, verts in enumerate(v):
    trees = [BVHTree.FromPolygons(verts.tolist(), r.faces[ids].tolist(), all_triangles=True) for ids in regions]
    for i in range(8):
        for j in range(i+1,8):
            hits = [[int(regions[i][a]), int(regions[j][b])] for a,b in trees[i].overlap(trees[j]) if not groups[regions[i][a]] & groups[regions[j][b]]]
            if hits:
                rows.append(dict(frame=frame, time=frame/120, legs=[i,j], hits=hits))
summary = []
for pair in sorted(set(tuple(row['legs']) for row in rows)):
    take = [row for row in rows if tuple(row['legs']) == pair]
    summary.append(dict(legs=pair, root_bones=[roots[i] for i in pair], samples=len(take), first=take[0]['time'], last=take[-1]['time'], max_triangle_pairs=max(len(row['hits']) for row in take)))
report = dict(passed=not rows, fps=120, samples=len(v), method=method, region_faces=[len(x) for x in regions], pairs=summary, rows=rows,
              limitation='All leg pairs, dominant branch surface regions above 50% face-mean weight. Shared welded vertices excluded. No torso, containment or continuous-time guarantee.')
(P / 'delivery/leg-overlap.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:value for k,value in report.items() if k != 'rows'}, indent=2))
