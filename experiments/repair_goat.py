"""Reversible goat skin repair and fixed-motion evaluation; no cloud calls."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from animagic.rig import load_rig
from animagic.stages.contact_cleanup import paw_groups
from animagic.stages.motion_quality import evaluate_mesh, load_baseline, sha256

OUT = Path('experiments/out/goat_repair')
SOURCE = Path('runs/goat-fresh/rig/rig_data.npz')
CONCEPT = next(Path('runs/goat-fresh/concepts').glob('the-mountain-goat*'))


def repair_weights(rig):
    """Smooth weights along welded surface edges and isolate distal limbs.

    Surface adjacency prevents diffusion directly across the gap between legs.
    Coincident UV/normal seam copies share weights. Existing torso/head weights
    remain unchanged. Limbs include all descendants of each inferred limb root.
    """
    groups = paw_groups(rig)
    for group in groups:
        root = min(group['bones'])
        bones = {root}
        for b, p in enumerate(rig.parents):
            if p in bones:
                bones.add(b)
        group['bones'] = sorted(bones)
    w = rig.weights.copy()
    limb_mass = np.stack([w[:, g['bones']].sum(1) for g in groups], axis=1)
    owner = limb_mass.argmax(1)
    active = limb_mass.max(1) > .5
    floor = rig.verts_world[:, 2].min()
    # Below the elbow/hock the limb must not be pulled by unrelated limbs.
    isolate = np.clip((.30-(rig.verts_world[:, 2]-floor)/rig.diag)/.12, 0, 1)
    for i, group in enumerate(groups):
        ids = np.flatnonzero(active & (owner == i))
        other = [b for j, g in enumerate(groups) if i != j for b in g['bones']]
        w[np.ix_(ids, other)] *= 1-isolate[ids, None]
    w /= w.sum(1, keepdims=True)
    # Work on the physical surface, welding only coincident seam copies.
    _, inv = np.unique(np.round(rig.verts_world/(rig.diag*1e-7)).astype(np.int64), axis=0, return_inverse=True)
    n = inv.max()+1
    edges = np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]])
    edges = np.unique(np.sort(inv[edges], axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    counts = np.bincount(inv)
    verts = np.zeros((n, 3)); np.add.at(verts, inv, rig.verts_world); verts /= counts[:, None]
    length = np.linalg.norm(verts[edges[:, 0]]-verts[edges[:, 1]], axis=1)
    val = 1/np.maximum(length, rig.diag*1e-5)
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    adj = sparse.csr_matrix((np.r_[val, val], (rows, cols)), shape=(n, n))
    norm = np.asarray(adj.sum(1)).ravel()
    transition = sparse.diags(1/np.maximum(norm, 1e-12)) @ adj
    initial = np.zeros((n, rig.n_bones)); np.add.at(initial, inv, w); initial /= counts[:, None]
    smoothed = initial.copy()
    for _ in range(40):
        smoothed = .1*initial + .9*(transition @ smoothed)
    strength = np.clip((limb_mass.max(1)-.15)/.5, 0, 1)
    w = (1-strength[:, None])*w + strength[:, None]*smoothed[inv]
    for i, group in enumerate(groups):
        ids = np.flatnonzero(active & (owner == i))
        other = [b for j, g in enumerate(groups) if i != j for b in g['bones']]
        w[np.ix_(ids, other)] *= 1-isolate[ids, None]
    # Match the existing four-influence runtime/export contract.
    top = np.argsort(w, axis=1)[:, -4:]
    limited = np.zeros_like(w)
    np.put_along_axis(limited, top, np.take_along_axis(w, top, axis=1), axis=1)
    limited /= limited.sum(1, keepdims=True)
    # Restrict this goat repair to the damaged distal front limbs. The first
    # full-leg diffusion trial increased hip strain; retain those source weights.
    front = np.isin(owner, [0, 1])
    lower = np.clip((.23-(rig.verts_world[:, 2]-floor)/rig.diag)/.07, 0, 1) * front
    limited = lower[:, None]*limited + (1-lower[:, None])*rig.weights
    top = np.argsort(limited, axis=1)[:, -4:]
    selected = np.zeros_like(limited)
    np.put_along_axis(selected, top, np.take_along_axis(limited, top, axis=1), axis=1)
    limited = selected/selected.sum(1, keepdims=True)
    return limited, {'scope': 'goat distal front limbs; upper limbs and hind limbs preserved', 'method': 'surface-screened diffusion + distal limb isolation',
                     'iterations': 40, 'screen_weight': .1, 'max_influences': 4,
                     'changed_vertices': int((np.abs(limited-rig.weights).max(1) > 1e-6).sum()),
                     'limb_bones': [g['bones'] for g in groups]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rig = load_rig(SOURCE)
    weights, info = repair_weights(rig)
    with np.load(SOURCE) as src:
        data = dict(src)
    data['weights'] = weights.astype(np.float32)
    np.savez_compressed(OUT/'weights.npz', **data)
    fixed = replace(rig, weights=weights)
    motion = CONCEPT/'fit/anim.bvh'
    report = {'input_hashes': {str(p): sha256(p) for p in (SOURCE, motion)}, 'repair': info,
              'before': evaluate_mesh(rig, load_baseline(rig, motion), playback='one-shot'),
              'after': evaluate_mesh(fixed, load_baseline(fixed, motion), playback='one-shot')}
    (OUT/'weights_report.json').write_text(json.dumps(report, indent=2))
    for name in ['before', 'after']:
        q = report[name]
        print(name, q['status'], [round(p['checks']['edge_strain_pct']['peak'], 2) for p in q['paws']], flush=True)


if __name__ == '__main__':
    main()
