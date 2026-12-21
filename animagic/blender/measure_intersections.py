"""Full triangle BVH overlap within explicit surface pairs, excluding rest seams.

Consumes evaluated meshes, not hulls or dominant-bone point samples. This is a
sampled surface crossing check, not signed volume containment or continuous CCD.
"""
import os
import sys
import json
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import make_parser, script_args, emit
from animagic import vcache


def intersections(vertices, faces, groups, regions, pairs):
    rows = []
    adjacency = [set(x) for x in groups]
    for t, v in enumerate(vertices):
        vv = v.tolist()
        trees = {name: BVHTree.FromPolygons(vv, faces[ids].tolist(), all_triangles=True, epsilon=0.)
                 for name, ids in regions.items()}
        checks = {}
        for a, b in pairs:
            aa, bb = regions[a], regions[b]
            hits = [[int(aa[i]), int(bb[j])] for i, j in trees[a].overlap(trees[b])
                    if not adjacency[aa[i]] & adjacency[bb[j]]]
            checks[f'{a}/{b}'] = hits
        rows.append(dict(sample=t, pairs=checks))
    return dict(passed=not any(h for row in rows for h in row['pairs'].values()), rows=rows,
                coverage={f'{a}/{b}': {'faces_a': len(regions[a]), 'faces_b': len(regions[b]),
                    'crossing_samples': sum(bool(row['pairs'][f'{a}/{b}']) for row in rows),
                    'pair_samples': sum(len(row['pairs'][f'{a}/{b}']) for row in rows)} for a, b in pairs},
                samples=len(rows), limitation='Declared surface pairs only. Rest-coincident adjacency excluded. '
                'No containment, minimum clearance, material thickness or continuous-time guarantee.')


def main():
    p = make_parser('measure surface intersections')
    p.add_argument('--cache', required=True)
    p.add_argument('--contract', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(script_args())
    cache = vcache.load(a.cache)
    cfg = json.loads(Path(a.contract).read_text())
    report = intersections(vcache.to_zup(cache['verts'], cache['up']), cache['faces'],
                           cfg['coincident_face_groups'], cfg['regions'], cfg['collision_pairs'])
    report['sample_fps'] = cache['fps']
    Path(a.out).write_text(json.dumps(report, indent=2)+'\n')
    emit(dict(ok=True, report=a.out, passed=report['passed'], samples=report['samples']))


if __name__ == '__main__':
    main()
