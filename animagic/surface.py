"""Geometric attachment evidence shared by rig preparation and motion checks.

Inference never rewrites render geometry. Boundary-edge pairs require a unique
opposite-directed match, compatible face normals, and the same render object.
Coincident point contacts alone are reported as ambiguous, not silently welded.
"""
from dataclasses import dataclass, asdict

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SurfacePolicy:
    version: int = 1
    endpoint_tolerance_pct_diag: float = .01
    coincident_tolerance_pct_diag: float = .0001
    separation_growth_pct_diag: float = .05
    minimum_normal_dot: float = -.25
    minimum_edge_tolerances: float = 10.


def infer_attachments(vertices, faces, objects=(), policy=SurfacePolicy(), *, bind_weights=None):
    v, f = np.asarray(vertices), np.asarray(faces)
    diag = float(np.linalg.norm(np.ptp(v, axis=0)))
    tolerance = diag*policy.endpoint_tolerance_pct_diag/100
    if not np.isfinite(v).all() or diag <= 0:
        raise ValueError('Invalid surface geometry')
    owner = np.zeros(len(v), dtype=int)
    for i, obj in enumerate(objects):
        owner[obj['v_offset']:obj['v_offset']+obj['v_count']] = i
    directed = np.concatenate([f[:, [0,1]], f[:, [1,2]], f[:, [2,0]]])
    face_ids = np.tile(np.arange(len(f)), 3)
    _, inverse, count = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = count[inverse] == 1
    edges, face_ids = directed[boundary], face_ids[boundary]
    points = v[edges]; lengths = np.linalg.norm(points[:, 1]-points[:, 0], axis=1)
    normals = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    tree = cKDTree(points.mean(1))
    choices = [[] for _ in edges]
    for a, b in sorted(tree.query_pairs(tolerance)):
        if lengths[a] < tolerance*policy.minimum_edge_tolerances or lengths[b] < tolerance*policy.minimum_edge_tolerances:
            continue
        if face_ids[a] == face_ids[b] or owner[edges[a,0]] != owner[edges[b,0]]:
            continue
        if normals[face_ids[a]]@normals[face_ids[b]] < policy.minimum_normal_dot:
            continue
        if np.linalg.norm(points[a]-points[b, ::-1], axis=1).max() <= tolerance:
            choices[a].append(b); choices[b].append(a)
    parent = np.arange(len(v))
    lo, hi = v.copy(), v.copy()
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return int(i)
    def join(a, b):
        a, b = root(a), root(b)
        if a == b:
            return True
        a, b = min(a,b), max(a,b)
        low, high = np.minimum(lo[a],lo[b]), np.maximum(hi[a],hi[b])
        if np.linalg.norm(high-low) > 2*tolerance:
            return False
        parent[b] = a; lo[a], hi[a] = low, high
        return True
    paired = []
    for a, candidate in enumerate(choices):
        if len(candidate) != 1:
            continue
        b = candidate[0]
        if b <= a or choices[b] != [a]:
            continue
        for x, y in zip(edges[a], edges[b, ::-1]):
            if not join(x,y):
                raise ValueError('Boundary matches form an excessive-diameter cluster; needs review')
        paired.append([int(a), int(b)])
    # Exact point-only contacts are kept separate, but large motion at them must
    # request review until the asset has a semantic surface contract.
    # A render roundtrip can perturb formerly identical copies by a few ulps.
    # Group these for REVIEW only; this never authorizes a surface weld.
    point_parent = np.arange(len(v))
    def point_root(i):
        while point_parent[i] != i:
            point_parent[i] = point_parent[point_parent[i]]; i = point_parent[i]
        return int(i)
    for a,b in sorted(cKDTree(v).query_pairs(diag*policy.coincident_tolerance_pct_diag/100)):
        if owner[a] == owner[b]:
            a,b = point_root(a),point_root(b); point_parent[max(a,b)] = min(a,b)
    _, exact_inverse, exact_counts = np.unique([point_root(i) for i in range(len(v))],return_inverse=True,return_counts=True)
    preserved = 0
    if bind_weights is not None:
        # An explicit pre-repair bind provides a stronger contract than position
        # alone: these copies already followed identical combinations of bones.
        # Preserve that behavior; never use the candidate's weights as evidence.
        bind_weights = np.asarray(bind_weights)
        if bind_weights.ndim != 2 or len(bind_weights) != len(v) or not np.isfinite(bind_weights).all():
            raise ValueError('Invalid reference bind weights')
        for i in np.flatnonzero(exact_counts > 1):
            ids = np.flatnonzero(exact_inverse == i)
            if np.ptp(bind_weights[ids],axis=0).max() <= 1e-8:
                preserved += 1
                for j in ids[1:]:
                    if not join(ids[0],j):
                        raise ValueError('Reference bind contact exceeds surface tolerance')
    _, first, mapping = np.unique([root(i) for i in range(len(v))], return_index=True, return_inverse=True)
    counts = np.bincount(mapping)
    groups = [np.flatnonzero(mapping == i) for i in np.flatnonzero(counts > 1)]
    ambiguous = [np.flatnonzero(exact_inverse == i) for i in np.flatnonzero(exact_counts > 1)
                 if len(np.unique(mapping[exact_inverse == i])) > 1]
    return {'mapping': mapping, 'groups': groups, 'ambiguous': ambiguous,
            'report': {'policy': asdict(policy), 'world_diagonal': diag,
                       'boundary_edges': len(edges), 'matched_edge_pairs': len(paired),
                       'attachment_groups': len(groups), 'ambiguous_coincident_groups': len(ambiguous),
                       'preserved_reference_bind_groups': preserved,
                       'render_vertices': len(v), 'surface_vertices': len(first),
                       'max_cluster_diameter_bound': float(np.linalg.norm(hi[first]-lo[first],axis=1).max())}}


def continuity_report(rest, motion, attachments, policy=SurfacePolicy()):
    diag = float(np.linalg.norm(np.ptp(rest,axis=0)))
    result = {'passed': True, 'threshold_pct_diag': policy.separation_growth_pct_diag,
              'inference': attachments['report'], 'intended': {}, 'ambiguous': {}}
    for label, groups in [('intended', attachments['groups']), ('ambiguous', attachments['ambiguous'])]:
        peak = 0.; failures = []; worst = None
        per_frame = np.zeros(len(motion))
        for ids in groups:
            a, b = np.triu_indices(len(ids),1)
            pairs = np.column_stack([ids[a],ids[b]])
            if not len(pairs):
                continue
            initial = np.linalg.norm(rest[pairs[:,0]]-rest[pairs[:,1]],axis=-1)
            lengths = np.linalg.norm(motion[:,pairs[:,0]]-motion[:,pairs[:,1]],axis=-1)
            growth = np.maximum(0,lengths-initial)/diag*100
            per_frame = np.maximum(per_frame,growth.max(1))
            if growth.max() > peak:
                frame, edge = np.unravel_index(growth.argmax(),growth.shape)
                peak = float(growth[frame,edge]); worst = {'frame':int(frame),'vertices':pairs[edge].tolist()}
            if growth.max() > policy.separation_growth_pct_diag:
                failures.append(ids.tolist())
        result[label] = {'passed': not failures, 'groups':len(groups), 'peak_growth_pct_diag':peak,
                         'worst':worst, 'failed_groups':failures,
                         'failed_frames':np.flatnonzero(per_frame > policy.separation_growth_pct_diag).tolist()}
        result['passed'] &= not failures
    return result


def surface_weights(vertices, faces, weights, attachments):
    mapping = attachments['mapping']; counts = np.bincount(mapping)
    v = np.zeros((len(counts),3)); w = np.zeros((len(counts),weights.shape[1]))
    np.add.at(v,mapping,vertices); v /= counts[:,None]
    np.add.at(w,mapping,weights); w /= counts[:,None]
    f = mapping[faces]
    if np.any(np.diff(np.sort(f,axis=1),axis=1) == 0):
        raise ValueError('Attachment map collapses a triangle; needs review')
    return v, f, w
