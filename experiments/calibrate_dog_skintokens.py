"""Action-independent, fixed-skeleton SkinTokens binding calibration experiment.

The dog anatomy/profile is explicit. This is not a shared default or an automatic
anatomy detector. Calibration never consumes the hop observations or fitted poses.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig

OUT = ROOT / 'experiments/out/dog_skintokens_calibration'
BASE = ROOT / 'experiments/out/dog_turn_hop_structure/orientation'
CHAINS = dict(front_right=[3, 4, 5, 6], front_left=[13, 14, 15, 16],
              hind_left=[21, 22, 23, 24, 25], hind_right=[26, 27, 28, 29, 30])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


def fk(r, degrees):
    # Same rest-armature XYZ convention as the existing hop fitter.
    local = Rotation.from_euler('xyz', np.deg2rad(degrees.reshape(-1, 3))).as_matrix()
    local = local.reshape(len(degrees), r.n_bones, 3, 3)
    rot = np.zeros_like(local)
    pos = np.zeros((len(degrees), r.n_bones, 3))
    for j, p in enumerate(r.parents):
        rot[:, j] = local[:, j] if p < 0 else rot[:, p] @ local[:, j]
        pos[:, j] = r.heads[j] if p < 0 else pos[:, p] + np.einsum(
            'fij,j->fi', rot[:, p], r.heads[j] - r.heads[p])
    return rot, pos


def skin(r, weights, rot, pos):
    result = np.zeros((len(rot), len(weights), 3))
    for j in range(r.n_bones):
        result += weights[None, :, j, None] * (np.einsum(
            'fij,vj->fvi', rot[:, j], r.verts_arm - r.heads[j]) + pos[:, j, None])
    return result


def regions(r):
    v = r.verts_arm
    masks = {'whole': np.ones(len(v), bool),
             'belly': (abs(v[:, 0]) < .08) & (v[:, 1] > -.1) &
                      (v[:, 1] < .2) & (v[:, 2] < .24)}
    for side, sign in [('left', 1), ('right', -1)]:
        for limb, y, top in [('front', v[:, 1] < -.08, .14),
                             ('hind', v[:, 1] > .15, .17)]:
            zone = (v[:, 0] * sign > .025) & y
            masks[f'{limb}_{side}_paw'] = zone & (v[:, 2] < .055)
            masks[f'{limb}_{side}_collar'] = zone & (v[:, 2] > .035) & (v[:, 2] < top)
    return masks


def geometry(r):
    edges = np.unique(np.sort(np.concatenate([
        r.faces[:, [0, 1]], r.faces[:, [1, 2]], r.faces[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(r.verts_arm[edges[:, 0]] - r.verts_arm[edges[:, 1]], axis=1)
    keep = lengths > 1e-6
    return edges[keep], lengths[keep]


def measure(r, vertices):
    edges, lengths = geometry(r)
    ratio = np.linalg.norm(vertices[:, edges[:, 0]] - vertices[:, edges[:, 1]], axis=-1) / lengths
    f = r.faces
    area0 = np.linalg.norm(np.cross(r.verts_arm[f[:, 1]] - r.verts_arm[f[:, 0]],
                                    r.verts_arm[f[:, 2]] - r.verts_arm[f[:, 0]]), axis=-1)
    areas = np.linalg.norm(np.cross(vertices[:, f[:, 1]] - vertices[:, f[:, 0]],
                                   vertices[:, f[:, 2]] - vertices[:, f[:, 0]]), axis=-1)
    result = {}
    for name, mask in regions(r).items():
        use = mask[edges].all(1)
        faces = mask[f].all(1) & (area0 > 1e-10)
        z = ratio[:, use]
        result[name] = dict(p95_log_strain=np.percentile(abs(np.log(np.maximum(z, 1e-8))), 95, axis=1).tolist(),
                            over2_fraction=(z > 2).mean(1).tolist(),
                            below_half_fraction=(z < .5).mean(1).tolist(),
                            collapsed_fraction=(areas[:, faces] / area0[faces] < .1).mean(1).tolist())
    return result


def poses():
    train, tn, held, hn = [], [], [np.zeros((31, 3))], ['neutral']
    groups = [[3, 13, 21, 26], [4, 14, 22, 27], [5, 15, 23, 28], [24, 29], [1, 2]]
    for group in groups:
        for sign in [-1, 1]:
            q = np.zeros((31, 3)); q[group, 0] = sign * (15 if group == [1, 2] else 30)
            train.append(q); tn.append(f'calibrate_{group}_{sign}')
    for sign in [-1, 1]:
        q = np.zeros((31, 3))
        q[[3, 13, 21, 26], 0] = -sign * 25
        q[[4, 14, 22, 27], 0] = sign * 45
        q[[5, 15, 23, 28], 0] = -sign * 25
        q[[24, 29], 0] = sign * 15
        train.append(q); tn.append(f'calibrate_coupled_{sign}')
    for name, chain in CHAINS.items():
        for j in chain[:-1]:
            for angle in [-45, 55]:
                q = np.zeros((31, 3)); q[j, 0] = angle
                held.append(q); hn.append(f'{name}_{j}_flex_{angle}')
        for axis in [1, 2]:
            q = np.zeros((31, 3)); q[chain[0], axis] = 15
            held.append(q); hn.append(f'{name}_splay_axis{axis}')
    # Unfitted coupled poses: these are stress tests, not known canine ground truth.
    for label, amount, asym in [('crouch', 1., False), ('extension', -.55, False),
                                ('asymmetric_landing', 1.2, True)]:
        q = np.zeros((31, 3))
        for name, chain in CHAINS.items():
            factor = amount * (.55 if asym and name.endswith('right') else 1.)
            q[chain[0], 0] = -35 * factor
            q[chain[1], 0] = 70 * factor
            q[chain[2], 0] = -40 * factor
            if len(chain) == 5: q[chain[3], 0] = 20 * factor
        held.append(q); hn.append(label)
    return np.array(train), tn, np.array(held), hn


def audit():
    OUT.mkdir(exist_ok=False)
    r = load_rig(BASE / 'rig_data.npz')
    train, tn, held, hn = poses()
    rot, pos = fk(r, held)
    vertices = skin(r, r.weights, rot, pos)
    np.savez_compressed(OUT / 'probes.npz', train=train, train_names=tn,
                        held=held, held_names=hn, held_R=rot, held_position=pos,
                        baseline=vertices)
    protocol = dict(
        path='Novel-motion video reconstruction; existing 31-bone SkinTokens rig retained.',
        hypothesis='Action-independent multi-pose weight calibration can reduce local stretch without moving joints or stiffening whole paws.',
        calibration='12 explicit synthetic bends; no hop observations or poses used in optimization.',
        held_out='40 neutral/isolated/asymmetric/coupled stress poses plus saved hop and trot regressions; not ground-truth anatomy.',
        fixed=['mesh', 'hierarchy', 'joint pivots', 'rest axes', 'motion limits', 'textures', 'at most four original influences per vertex'],
        candidate='Optimize static skin weights over original nonzero supports. Tie coincident seam copies. Protect head/ears/tail and all vertices outside torso/legs. No new bones or morphs.',
        objective='Fixed-pose edge vectors transported by the closest proper rotation of the baseline blended edge transform; bounded weight change and surface displacement regularization.',
        budget=dict(lbfgs_iterations=100, max_evaluations=125, weight_delta_max=.25, displacement_scale_over_height=.015),
        loss_weights=dict(edge_transport=1., displacement=.02, weight_change=.005),
        gates=dict(neutral_error_max=1e-6, protected_motion_error_max=1e-8,
                   each_held_region_p95_allowance='baseline*1.10 + .01',
                   held_mean_regional_strain_improvement_min=.10,
                   held_surface_displacement_p95_over_height_max=.015,
                   frozen_hop_each_region_p95_allowance='baseline*1.10 + .01',
                   refit_source_p95_regression_pixels_max=2.,
                   no_new_influences=True),
        evidence_policy='No blanket rig qualification: stress poses test deformation, not anatomical validity/contact. Hard-coded case bounds remain unvalidated.',
        hashes={str(p.relative_to(ROOT)): sha(p) for p in [BASE/'rig_data.npz', BASE/'motion.npz', BASE/'evaluated.npz', BASE/'annotations.json', BASE/'camera.json', Path(__file__)]})
    save('protocol.json', protocol)
    metrics = measure(r, vertices); save('baseline-probes.json', metrics)
    for n, m in metrics.items():
        a = np.array(m['p95_log_strain']); i = int(a.argmax())
        print(n, 'worst', hn[i], round(a[i], 4))


def optimize():
    import torch
    assert not (OUT/'rig_data.npz').exists(), 'Preserve candidate'
    torch.set_num_threads(4)
    start = time.time()
    r = load_rig(BASE/'rig_data.npz'); z = np.load(OUT/'probes.npz')
    prot = json.loads((OUT/'protocol.json').read_text())
    assert all(sha(ROOT/p) == h for p, h in prot['hashes'].items())
    # Seam copies start with exactly identical weights. Share parameters.
    _, representatives, inverse = np.unique(r.verts_arm.round(6), axis=0, return_index=True, return_inverse=True)
    assert np.max(abs(r.weights-r.weights[representatives][inverse])) < 1e-8
    v = r.verts_arm[representatives]; w0 = r.weights[representatives]
    active = (v[:, 2] < .36) & (v[:, 1] < .335)
    supports = np.argsort(-w0, axis=1, kind='stable')[:, :4]
    weights0 = np.take_along_axis(w0, supports, axis=1)
    rot, pos = fk(r, z['train'])
    moved = np.einsum('pvkij,vkj->pvki', rot[:, supports], v[:, None] - r.heads[supports]) + pos[:, supports]
    baseline = (moved * weights0[None, :, :, None]).sum(2)
    original_edges, _ = geometry(r)
    edges = np.unique(np.sort(inverse[original_edges], axis=1), axis=0)
    edges = edges[active[edges].any(1)]
    delta = v[edges[:, 0]]-v[edges[:, 1]]
    lens = np.linalg.norm(delta, axis=1)
    edges, delta, lens = edges[lens>1e-6], delta[lens>1e-6], lens[lens>1e-6]
    # Baseline orientation supplies direction only; the polar factor removes
    # LBS scale/shear from the target. Targets remain independent of the hop.
    blended = np.einsum('vk,pvkij->pvij', weights0, rot[:, supports])
    average = (blended[:, edges[:, 0]]+blended[:, edges[:, 1]])*.5
    u, _, vt = np.linalg.svd(average)
    det = np.linalg.det(u@vt)
    u[:, :, :, 2] *= np.where(det < 0, -1., 1.)[:, :, None]
    target = np.einsum('peij,ej->pei', u@vt, delta)
    dtype = torch.float64
    t = lambda a: torch.tensor(a, dtype=dtype)
    ids = np.flatnonzero(active)
    w = t(weights0); par = torch.nn.Parameter(t(np.zeros((len(ids), 4))))
    movedt, bt, targett = t(moved), t(baseline), t(target)
    edge0, edge1 = edges.T
    scale = t(np.maximum(lens, .002*np.ptp(v[:, 2])))
    valid = t(weights0[ids]>0)
    opt = torch.optim.LBFGS([par], max_iter=100, max_eval=125, lr=.8,
                           line_search_fn='strong_wolfe', tolerance_change=1e-10)
    history = []
    # A convex mixture keeps every component within .25 of its original value.
    def current():
        logits = torch.log(t(weights0[ids])+1e-30)+par
        proposal = torch.softmax(logits.masked_fill(valid==0, -1e30), -1)
        out = w.clone(); out[ids] = .75*w[ids]+.25*proposal
        return out
    def closure():
        opt.zero_grad(); ww = current(); y = (movedt*ww[None, :, :, None]).sum(2)
        residual = (y[:, edge0]-y[:, edge1]-targett)/scale[None, :, None]
        shape = residual.square().sum(-1).mean()
        disp = ((y-bt)/(.015*np.ptp(v[:, 2]))).square().sum(-1).mean()
        change = ((ww-w)/.25).square().mean()
        loss = shape + .02*disp + .005*change
        loss.backward(); history.append([float(loss.detach()), float(shape.detach()), float(disp.detach())])
        if len(history)%20 == 0: print('calibration', len(history), history[-1], flush=True)
        return loss
    opt.step(closure)
    ww = current().detach().numpy()
    dense = np.zeros_like(w0); np.put_along_axis(dense, supports, ww, axis=1)
    dense[~active] = w0[~active]
    weights = dense[inverse]
    # Preserve protected float32 rows exactly and serialization-normalized weights.
    weights = weights.astype(np.float32)
    data = dict(np.load(BASE/'rig_data.npz')); data['weights'] = weights
    np.savez_compressed(OUT/'rig_data.npz', **data)
    assert np.all(weights[r.weights==0]==0) and (weights>0).sum(1).max()<=4
    assert abs(weights-r.weights).max()<.250001
    cand = skin(r, weights, z['held_R'], z['held_position'])
    np.savez_compressed(OUT/'candidate-probes.npz', vertices=cand)
    metrics = measure(r, cand); save('candidate-probes.json', metrics)
    bm = json.loads((OUT/'baseline-probes.json').read_text())
    a, b = [], []; regional = {}
    for name in metrics:
        x = np.array(bm[name]['p95_log_strain']); y = np.array(metrics[name]['p95_log_strain'])
        a.extend(x); b.extend(y)
        regional[name] = dict(baseline_worst=float(x.max()), candidate_worst=float(y.max()),
                             max_regression=float((y-x).max()), passed=bool(np.all(y<=x*1.10+.01)))
    displacement = np.linalg.norm(cand-z['baseline'], axis=-1)/np.ptp(v[:, 2])
    protected = ~active[inverse]
    report = dict(elapsed_seconds=time.time()-start, history=history,
                  improvement=1-float(np.mean(b)/np.mean(a)), regions=regional,
                  p95_displacement_over_height=float(np.percentile(displacement,95)),
                  max_displacement_over_height=float(displacement.max()),
                  protected_vertices=int(protected.sum()),
                  protected_error=float(abs(cand[:, protected]-z['baseline'][:, protected]).max()),
                  neutral_error=float(abs(cand[0]-r.verts_arm).max()),
                  changed_vertices=int((abs(weights-r.weights).max(1)>1e-8).sum()),
                  fixed_skeleton=True, no_new_influences=True,
                  max_weight_change=float(abs(weights-r.weights).max()))
    report['gates'] = dict(regions=all(x['passed'] for x in regional.values()),
                           average_improvement=report['improvement']>=.10,
                           displacement=report['p95_displacement_over_height']<=.015,
                           neutral=report['neutral_error']<=1e-6,
                           protected=report['protected_error']<=1e-8)
    report['status'] = 'probe_gates_passed' if all(report['gates'].values()) else 'probe_gates_failed'
    save('calibration-metrics.json', report)
    print(json.dumps({k:x for k,x in report.items() if k!='history'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['audit', 'optimize'])
    args = parser.parse_args()
    {'audit': audit, 'optimize': optimize}[args.stage]()
