"""Apply a validated, index-matched weight table to a separate rig copy."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from _common import export_glb, import_glb, make_parser, reset_scene, script_args, single_armature, emit


def main():
    parser = make_parser('Replace skin weights without changing rest geometry')
    parser.add_argument('--input', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--blend', required=True)
    args = parser.parse_args(script_args())
    if Path(args.input).resolve() == Path(args.out).resolve():
        raise ValueError('Repair must be written to a separate output')
    with np.load(args.weights, allow_pickle=False) as z:
        weights, rest = z['weights'], z['verts_world']
        names, objects = json.loads(str(z['bone_names'])), json.loads(str(z['objects']))
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.allclose(weights.sum(1), 1, atol=1e-6):
        raise ValueError('Weights must be finite, nonnegative and normalized')
    if np.any((weights > 0).sum(1) > 4):
        raise ValueError('Expected at most four influences per vertex')
    reset_scene()
    import_glb(args.input)
    arm = single_armature()
    arm.data.pose_position = 'REST'
    if set(names) != set(arm.data.bones.keys()):
        raise ValueError('Skeleton names do not match')
    max_error = 0.
    for entry in objects:
        obj = bpy.data.objects[entry['name']]
        start, n = entry['v_offset'], entry['v_count']
        if len(obj.data.vertices) != n:
            raise ValueError('Vertex count changed')
        points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        error = float(np.linalg.norm(points-rest[start:start+n], axis=1).max())
        max_error = max(max_error, error)
        if error > 1e-6:
            raise ValueError('Rest vertex order/position mismatch')
        for group in list(obj.vertex_groups):
            if group.name in names:
                obj.vertex_groups.remove(group)
        groups = [obj.vertex_groups.new(name=name) for name in names]
        for i, row in enumerate(weights[start:start+n]):
            for b in np.flatnonzero(row):
                groups[b].add([i], float(row[b]), 'REPLACE')
    arm.data.pose_position = 'POSE'
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(args.blend).resolve()))
    export_glb(args.out, animations=False)
    emit({'ok': True, 'out': args.out, 'blend': args.blend, 'rest_vertex_error': max_error,
          'vertices': len(weights), 'bones': len(names), 'max_influences': int((weights > 0).sum(1).max())})


main()
