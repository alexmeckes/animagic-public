"""Conservative, exact-position seam map for an isolated rigging experiment.

Join endpoints only across an oppositely wound, two-face geometric edge.
Point contacts, coincident shells, and nonmanifold edges do not authorize joins.
The render mesh is never modified. This is not semantic surface certification.
"""
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def components(faces, count):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    return int(connected_components(graph, directed=False, return_labels=False))


def seam_surface(vertices, faces, skin):
    _, positions = np.unique(vertices, axis=0, return_inverse=True)
    edges = defaultdict(list)
    for face_id, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            pa, pb = int(positions[a]), int(positions[b])
            if pa != pb:
                edges[tuple(sorted((pa, pb)))].append((int(a), int(b), face_id))
    parent = np.arange(len(vertices))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    joined_edges = 0
    for records in edges.values():
        if len(records) != 2:
            continue
        (a, b, fa), (c, d, fb) = records
        if positions[a] != positions[d] or positions[b] != positions[c]:
            continue
        # Duplicate/opposed triangles are overlapping shells, not a seam.
        if set(positions[faces[fa]]) == set(positions[faces[fb]]):
            continue
        if a != d or b != c:
            joined_edges += 1
            join(a, d); join(b, c)
    _, first, inverse = np.unique([root(i) for i in range(len(vertices))], return_index=True, return_inverse=True)
    counts = np.bincount(inverse)
    weights = np.zeros((len(first), skin.shape[1]))
    np.add.at(weights, inverse, skin)
    weights /= counts[:, None]
    welded_faces = inverse[faces]
    if not np.array_equal(vertices[first][welded_faces], vertices[faces]):
        raise ValueError('Rigging surface changed triangle positions')
    if np.any(np.diff(np.sort(welded_faces, axis=1), axis=1) == 0):
        raise ValueError('Degenerate welded triangle; inspect input')
    report = {'render_vertices': len(vertices), 'rigging_vertices': len(first),
              'triangles': len(faces), 'joined_edge_pairs': joined_edges,
              'seam_groups': int((counts > 1).sum()),
              'vertices_in_seam_groups': int(counts[counts > 1].sum()),
              'components_before': components(faces, len(vertices)),
              'components_after': components(welded_faces, len(first)),
              'max_input_weight_change': float(np.abs(skin-weights[inverse]).max()),
              'triangle_positions_identical': True}
    return dict(vertices=vertices[first], faces=welded_faces, skin=weights,
                render_to_surface=inverse, surface_first=first), report


def average_to_seams(skin, inverse):
    averaged = np.zeros((int(inverse.max())+1, skin.shape[1]))
    np.add.at(averaged, inverse, skin)
    averaged /= np.bincount(inverse)[:, None]
    return averaged[inverse]
