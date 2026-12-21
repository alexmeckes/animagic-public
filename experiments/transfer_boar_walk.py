"""Transfer frozen ActionMesh motion onto the original boar's fixed topology."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig
from experiments.transfer_actionmesh_dense import field

CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "dense"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    begin = time.time()
    rig = load_rig(CASE / "skintokens/rig-data.npz")
    recovery = np.load(CASE / "recovery/aligned.npz")
    motion = recovery["vertices"].astype(np.float64)
    x_full = rig.verts_world
    original = np.load(CASE / "original-mesh.npz")
    assert len(motion) == 31 and len(x_full) == len(original["vertices"])
    assert np.linalg.norm(x_full - original["vertices"], axis=1).max() < 1e-5

    # The close opening registration allows one fixed spatial correspondence.
    # Keep four leg quadrants and the curled tail separate from the body.
    def regions(v):
        side = np.where(v[:, 0] < 0, -1, 1)
        fore = np.where(v[:, 1] < 0, -1, 1)
        leg = np.where((v[:, 2] < .30) & (abs(v[:, 0]) > .045), 2 * (fore > 0) + (side > 0) + 1, 0)
        return np.where((v[:, 1] > .37) & (v[:, 2] > .34), 5, leg)

    # UV seams duplicate coordinates; solve on welded positions, then restore them.
    x, first, inverse = np.unique(np.round(x_full, 6), axis=0, return_index=True, return_inverse=True)
    x = x_full[first]
    labels = regions(x)
    source_labels = regions(motion[0])
    k = 24
    indices = np.empty((len(x), k), np.int32)
    distances = np.empty((len(x), k))
    for label in range(6):
        take = np.flatnonzero(labels == label)
        eligible = np.flatnonzero(source_labels == label)
        if len(eligible) < k:
            eligible = np.arange(len(motion[0]))
        dist, ix = cKDTree(motion[0, eligible]).query(x[take], k=k)
        indices[take], distances[take] = eligible[ix], dist
    sigma = np.maximum(np.median(distances, axis=1), 1e-5)
    weights = np.exp(-.5 * (distances / sigma[:, None]) ** 2)
    weights /= weights.sum(1)[:, None]
    reference = motion[0, indices]
    centers = np.einsum("nk,nkj->nj", weights, reference)
    offset = reference - centers[:, None]

    faces = inverse[rig.faces]
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    a, b = edges.T
    rest = x[a] - x[b]
    length = np.linalg.norm(rest, axis=1)
    stiffness = np.clip((.01 / np.maximum(length, 1e-8)) ** 2, 1, 1000)
    incidence = coo_matrix((np.r_[np.ones(len(edges)), -np.ones(len(edges))],
                            (np.r_[np.arange(len(edges)), np.arange(len(edges))], np.r_[a, b])),
                           shape=(len(edges), len(x))).tocsc()
    lam = .25
    solve = splu((incidence.T @ diags(stiffness) @ incidence + diags(np.full(len(x), lam))).tocsc())
    dense = []
    raw_dense = []
    for frame in motion:
        raw, rotations, _ = field(frame, indices, weights, offset, centers, x, np.zeros(3), 1.)
        goal_edges = np.einsum("eij,ej->ei", .5 * (rotations[a] + rotations[b]), rest)
        smooth = solve.solve(incidence.T @ (stiffness[:, None] * goal_edges) + lam * raw)
        raw_dense.append(raw)
        dense.append(smooth)
    dense = np.asarray(dense)
    raw_dense = np.asarray(raw_dense)
    seam_offset = x_full - x[inverse]
    candidate = dense[:, inverse] + seam_offset
    unconstrained = raw_dense[:, inverse] + seam_offset
    opening = float(np.abs(candidate[0] - x_full).max())
    assert opening < 1e-6 and np.isfinite(candidate).all()
    np.savez_compressed(OUT / "candidate.npz", vertices=candidate, faces=rig.faces, fps=6)
    np.savez_compressed(OUT / "unconstrained.npz", vertices=unconstrained, faces=rig.faces, fps=6)
    np.savez_compressed(OUT / "correspondence.npz", indices=indices, weights=weights, first=first, inverse=inverse, labels=labels)
    edge_rest = np.linalg.norm(x[a] - x[b], axis=-1)
    edge_moved = np.linalg.norm(dense[:, a] - dense[:, b], axis=-1)
    ratio = edge_moved / np.maximum(edge_rest[None], 1e-8)
    report = {
        "representation": "Original boar vertex topology with ActionMesh-driven dense motion; no bones in this artifact",
        "frames": len(candidate), "fps": 6, "opening_max_error": opening,
        "nearest_source_distance_p95": float(np.percentile(distances[:, 0], 95)),
        "edge_ratio_p01_p99": np.percentile(ratio, [1, 99]).tolist(),
        "edge_ratio_max": float(ratio.max()), "elapsed_seconds": time.time() - begin,
        "method": "Fixed opening correspondence, six anatomical regions, 24-point rigid patches, screened edge solve, no temporal smoothing",
        "hashes": {str(p.relative_to(ROOT)): sha(p) for p in [CASE / "recovery/aligned.npz", CASE / "skintokens/rig-data.npz", CASE / "original-mesh.npz", Path(__file__)]},
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
