"""Deterministic surface preparation and fail-closed roundtrip checks."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def samples(v, f, count=20000, seed=442, normals=False):
    tri = v[f].astype(float)
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(f), count, p=lengths/lengths.sum())
    uv = rng.random((count, 2))
    uv[uv.sum(1)>1] = 1-uv[uv.sum(1)>1]
    p = tri[ids, 0]+uv[:, :1]*(tri[ids, 1]-tri[ids, 0])+uv[:, 1:]*(tri[ids, 2]-tri[ids, 0])
    return np.concatenate([p, cross[ids]/lengths[ids, None]], 1) if normals else p


def largest_area(v, f):
    used, inverse = np.unique(f, return_inverse=True)
    v, f = v[used], inverse.reshape(f.shape)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))).tocsr()
    n, labels = connected_components(graph, directed=False)
    area = np.linalg.norm(np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]]), axis=1)/2
    sums = np.bincount(labels[f[:, 0]], weights=area, minlength=n)
    return dict(nonzero_area_components=int((sums>0).sum()), largest_component_area_fraction=float(sums.max()/sums.sum()))


def roundtrip_metrics(target_v, target_f, decoded_v, decoded_f, height, limits):
    a, b = samples(target_v, target_f), samples(decoded_v, decoded_f, seed=443)
    distances = [cKDTree(b).query(a, workers=4)[0]/height, cKDTree(a).query(b, workers=4)[0]/height]
    center = np.median(a, axis=0)
    rows = []
    for direction, (points, d) in enumerate(zip([a, b], distances)):
        octants = ((points>center)*np.array([1, 2, 4])).sum(1)
        for k in range(8):
            selected = d[octants==k]
            if len(selected)>=100:
                rows.append(dict(direction=direction, octant=k, samples=len(selected), p95_over_height=float(np.percentile(selected, 95))))
    component = largest_area(decoded_v, decoded_f)
    result = dict(p95_over_height=max(float(np.percentile(d, 95)) for d in distances),
        p99_over_height=max(float(np.percentile(d, 99)) for d in distances), octants=rows,
        max_octant_p95_over_height=max(r['p95_over_height'] for r in rows), **component)
    result['checks'] = {k: result[k]<=value for k, value in limits.items() if k!='min_largest_component_area_fraction'}
    result['checks']['connected_area'] = component['largest_component_area_fraction']>=limits['min_largest_component_area_fraction']
    result['passed'] = all(result['checks'].values())
    return result


def align(source, target):
    x, y = source, target
    matrix, translation = np.eye(3), np.zeros(3)
    tree = cKDTree(y)
    for _ in range(40):
        d, ids = tree.query(x@matrix+translation, workers=4)
        keep = d<=np.quantile(d, .7)
        a, b = x[keep], y[ids[keep]]
        am, bm = a.mean(0), b.mean(0)
        ac, bc = a-am, b-bm
        u, _, vt = np.linalg.svd(ac.T@bc)
        flip = np.eye(3)
        flip[-1, -1] = np.linalg.det(u@vt)
        rotation = u@flip@vt
        scale = np.sum((ac@rotation)*bc)/np.sum(ac*ac)
        matrix = scale*rotation
        translation = bm-am@matrix
    return matrix, translation, scale, rotation


def query_indices(features, seed=44):
    # The upstream torch_cluster import is disabled. Use deterministic greedy
    # CPU FPS on the same 8192-point random subset, starting from its first row.
    selected = np.random.default_rng(seed).choice(len(features), 8192, replace=False)
    p = features[selected, :3].astype(float)
    minimum = np.full(len(p), np.inf)
    indices, current = [], 0
    for _ in range(2048):
        indices.append(current)
        minimum = np.minimum(minimum, ((p-p[current])**2).sum(1))
        current = int(np.argmax(minimum))
    return selected[np.asarray(indices)]
