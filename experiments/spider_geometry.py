"""Deterministic foot regions on the original eight-legged spider surface."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def foot_regions(vertices, faces):
    u, _, inv = np.unique(np.round(vertices, 6), axis=0, return_index=True, return_inverse=True)
    f = inv[faces]
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    low = u[:, 2] < u[:, 2].min() + .125 * np.ptp(u[:, 2])
    e = edges[low[edges].all(1)]
    graph = coo_matrix((np.ones(len(e)*2), (np.r_[e[:,0], e[:,1]], np.r_[e[:,1], e[:,0]])), shape=(len(u),len(u)))
    _, labels = connected_components(graph, directed=False)
    parts = [np.flatnonzero((labels == i) & low) for i in np.unique(labels[low])]
    parts = [x for x in parts if len(x) >= 8]
    assert len(parts) == 8, f'Expected eight geometric foot patches; found {len(parts)}'
    parts.sort(key=lambda ix: (u[ix,0].mean() > 0, u[ix,1].mean()))
    masks = np.array([np.isin(inv, ix) for ix in parts])
    names = [f'{side}_foot_{i+1}' for side in ['negative_x','positive_x'] for i in range(4)]
    centers = np.array([vertices[m].mean(0) for m in masks])
    return names, masks, centers


if __name__ == '__main__':
    from pathlib import Path
    import json
    p = Path(__file__).resolve().parents[1]/'experiments/out/spider_walk'
    a = np.load(p/'original-mesh.npz');names,masks,centers = foot_regions(a['vertices'],a['faces'])
    np.savez_compressed(p/'foot-regions.npz',names=names,masks=masks,centers=centers)
    print(json.dumps(dict(feet=len(names),vertices_per_foot=masks.sum(1).tolist(),method='Welded connected components below12.5% of original body height; ordered by world X side then Y.'),indent=2))
