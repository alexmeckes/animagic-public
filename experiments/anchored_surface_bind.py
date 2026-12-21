"""Experimental action-independent, confidence-anchored surface binding.

One screened harmonic solve on an explicitly authorized rigging surface. This
uses prediction confidence as a heuristic, not anatomical truth. No source
motion, evaluation poses, bone labels, or character-specific regions are inputs.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def repair(vertices, faces, weights, mapping, *, confidence=.95, screening=.1):
    vertices = np.asarray(vertices, dtype=float)
    weights = np.asarray(weights, dtype=float)
    faces = np.asarray(faces)
    mapping = np.asarray(mapping)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError('Expected nonempty XYZ vertices')
    if (weights.ndim != 2 or weights.shape[0] != len(vertices) or not weights.shape[1]
            or not np.isfinite(vertices).all() or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.allclose(weights.sum(1), 1, atol=1e-10, rtol=0)):
        raise ValueError('Expected normalized finite nonnegative binding')
    if not 0 < confidence <= 1 or not np.isfinite(screening) or screening <= 0:
        raise ValueError('Invalid confidence or screening')
    if (mapping.shape != (len(vertices),) or mapping.dtype.kind not in 'iu'
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or not len(faces) or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Invalid faces or surface mapping')
    groups, first = np.unique(mapping, return_index=True)
    if not np.array_equal(groups, np.arange(len(groups))):
        raise ValueError('Expected contiguous authorized surface groups')
    v, w = vertices[first], weights[first]
    if (not np.allclose(vertices, v[mapping], atol=1e-12, rtol=0)
            or not np.allclose(weights, w[mapping], atol=1e-12, rtol=0)):
        raise ValueError('Surface groups disagree in position or original binding')
    f = mapping[faces]
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    diag = np.linalg.norm(np.ptp(v, axis=0))
    if diag <= 0:
        raise ValueError('Degenerate surface')
    good = lengths > diag*1e-12
    edges, lengths = edges[good], lengths[good]
    # Positive inverse-length conductance: scale invariant after degree screening,
    # with a maximum principle. No geometric-nearest-neighbor cross-shell edges.
    c = diag / lengths
    a = sparse.coo_matrix((np.r_[c, c], (np.r_[edges[:, 0], edges[:, 1]],
                         np.r_[edges[:, 1], edges[:, 0]])), shape=(len(v), len(v))).tocsr()
    degree = np.asarray(a.sum(1)).ravel()
    anchors = (w.max(1) >= confidence) | (degree == 0)
    free = ~anchors
    out = w.copy()
    if free.any():
        system = sparse.diags((1+screening)*degree) - a
        rhs = screening*degree[free, None]*w[free] + a[free][:, anchors] @ w[anchors]
        out[free] = spsolve(system[free][:, free].tocsc(), rhs)
        if not np.isfinite(out).all() or out.min() < -1e-10 or not np.allclose(out.sum(1), 1, atol=1e-8):
            raise RuntimeError('Harmonic solve violated the binding simplex')
        out[free] = np.maximum(out[free], 0)
        out[free] /= out[free].sum(1, keepdims=True)
    report = {'method': 'confidence-anchored screened harmonic surface binding',
              'confidence': confidence, 'screening': screening, 'surface_vertices': len(v),
              'anchors': int(anchors.sum()), 'free_vertices': int(free.sum()),
              'surface_edges': len(edges), 'max_weight_change': float(abs(out-w).max()),
              'anchor_max_weight_change': float(abs(out[anchors]-w[anchors]).max()) if anchors.any() else 0.,
              'limitations': ['High decoder confidence can be anatomically wrong.',
                             'Continuity and smoothness do not certify articulation.',
                             'Only supplied, authorized surface groups are coupled.']}
    return out[mapping], report
