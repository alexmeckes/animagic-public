"""Array-only input/conditioning checks; never infer correspondence from weights."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree


def corner_rows(source_vertices, source_faces, target_vertices, target_faces, tolerance):
    """Return target->source row identity; reject seam merges and changed triangles."""
    v = np.asarray(source_vertices); f = np.asarray(source_faces)
    unique, inverse = np.unique(v, axis=0, return_inverse=True)
    distance, positions = cKDTree(unique).query(target_vertices)
    if distance.max() > tolerance: raise ValueError('Surface positions differ')
    signatures = defaultdict(list)
    for i, face in enumerate(f): signatures[tuple(sorted(inverse[face]))].append(i)
    if any(len(a) != 1 for a in signatures.values()): raise ValueError('Ambiguous source triangles')
    mapping = np.full(len(target_vertices), -1, int); seen = []
    for face in target_faces:
        matches = signatures.get(tuple(sorted(positions[face])), [])
        if len(matches) != 1: raise ValueError('Missing unique triangle')
        sf = f[matches[0]]; seen.append(matches[0])
        for row in face:
            corners = sf[inverse[sf] == positions[row]]
            if len(corners) != 1: raise ValueError('Ambiguous corner')
            j = int(corners[0])
            if mapping[row] != -1 and mapping[row] != j: raise ValueError('Merged distinct seam rows')
            mapping[row] = j
    if sorted(seen) != list(range(len(f))) or np.any(mapping < 0): raise ValueError('Missing surface coverage')
    return mapping, {'triangle_bijection': True, 'source_rows_covered': len(np.unique(mapping)),
                     'max_position_error': float(distance.max())}


def audit_joints(source_names, source_heads, source_parents, conditioned_names, conditioned_heads,
                 conditioned_parents, *, tolerance):
    """Check known semantic names and unchanged surviving rest hierarchy/positions."""
    if len(set(conditioned_names)) != len(conditioned_names): raise ValueError('Duplicate conditioned names')
    ix = {n: i for i, n in enumerate(source_names)}
    if any(n not in ix for n in conditioned_names): raise ValueError('Unknown conditioned joint')
    columns = np.array([ix[n] for n in conditioned_names])
    errors = np.linalg.norm(np.asarray(source_heads)[columns]-conditioned_heads, axis=1)
    expected = []
    for old in columns:
        p = int(source_parents[old])
        while p >= 0 and source_names[p] not in conditioned_names: p = int(source_parents[p])
        expected.append(-1 if p < 0 else conditioned_names.index(source_names[p]))
    if not np.array_equal(expected, conditioned_parents): raise ValueError('Conditioning changed source hierarchy')
    if errors.max() > tolerance: raise ValueError('Conditioning changed source joint positions')
    return columns, {'removed_names': [n for n in source_names if n not in conditioned_names],
                     'max_rest_joint_error': float(errors.max()), 'hierarchy_preserved_for_surviving_joints': True}
