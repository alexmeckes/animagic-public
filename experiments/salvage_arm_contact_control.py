"""Frozen synthetic arm control for the current visible-centroid/contact fitter.

prepare -> Blender triangle audit -> fit -> audit -> Blender triangle audit.
Truth parameters are used only for authoring, the declared truth-start control,
and evaluation. Perturbed fits see saved 2D observations, not truth 3D targets.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch
import trimesh
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.salvage_walk_posture_fit import setup, vertices
from experiments.salvage_walk_visibility import HandRaster
from experiments.salvage_goofy_fall import dump, sha
from animagic.stages.ik import axis_angle_to_matrix

OUT = ROOT / 'experiments/out/salvage_arm_contact_control'
RIG = ROOT / 'experiments/out/salvage_walk_crotch_fit'
REGIONS = ROOT / 'experiments/out/salvage_walk_arm_intersection/regions.npz'
N, T = 17, 64
KNOTS = np.r_[np.zeros(4), np.linspace(0, 1, 15)[1:-1], np.ones(4)]
VARIANTS = ['truth', 'initial', 'truth_start_full', 'perturbed_full', 'perturbed_image']


class Control:
    def __init__(self):
        self.r, self.cam, self.m, _ = setup()
        self.B = torch.tensor(BSpline.design_matrix(np.linspace(0, 1, T), KNOTS, 3).toarray())
        self.dom = self.r.weights.argmax(1)
        self.cf = torch.tensor(self.r.weights[:, :, None] *
                               (self.r.verts_arm[:, None] - self.r.heads[None]))
        self.wt = torch.tensor(self.r.weights)
        self.hands = [np.flatnonzero(self.dom == j) for j in [15, 21]]
        self.hc = torch.stack([self.cf[x].mean(0) for x in self.hands])
        self.hw = torch.stack([self.wt[x].mean(0) for x in self.hands])
        self.ids = np.flatnonzero(np.isin(self.dom, [14, 15, 20, 21]))[::2]
        self.raster = HandRaster(self.r, self.cam)

    def motion(self, raw):
        v = torch.einsum('tn,nsa->tsa', self.B, raw)
        swing = .95 * v[:, :, 0].tanh()
        abd = .45 + .42 * v[:, :, 1].tanh()
        flex = .26 + .26 * v[:, :, 2].tanh()
        yaw = .785 * v[:, :, 3].tanh()
        G = list(torch.eye(3).repeat(T, 22, 1, 1).unbind(1))
        P = list(torch.tensor(self.r.heads).repeat(T, 1, 1).unbind(1))
        zero = torch.zeros(T)
        for s, (u, e, h) in enumerate([(13, 14, 15), (19, 20, 21)]):
            sign = 1 if s == 0 else -1
            plane = axis_angle_to_matrix(torch.stack([zero, zero, yaw[:, s]], -1))
            down = axis_angle_to_matrix(torch.stack([zero, sign * (np.pi/2-abd[:, s]), zero], -1))
            G[u] = plane @ axis_angle_to_matrix(torch.stack([swing[:, s], zero, zero], -1)) @ down
            G[e] = plane @ axis_angle_to_matrix(torch.stack([swing[:, s]-flex[:, s], zero, zero], -1)) @ down
            G[h] = G[e]
            P[e] = P[u] + (G[u] @ (self.m.heads[e]-self.m.heads[u])[:, None])[..., 0]
            P[h] = P[e] + (G[e] @ (self.m.heads[h]-self.m.heads[e])[:, None])[..., 0]
        return torch.stack(G, 1), torch.stack(P, 1), torch.stack([swing, abd, flex, yaw], -1)

    def save(self, name, raw):
        assert not (OUT / (name+'.npz')).exists(), 'Preserve completed control'
        with torch.no_grad():
            G, P, a = self.motion(torch.tensor(raw))
        z = dict(R=G.numpy(), position=P.numpy(), fps=np.array(12.8))
        z['local'] = z['R'].copy()
        for j, p in enumerate(self.r.parents):
            if p >= 0:
                z['local'][:, j] = z['R'][:, p].swapaxes(-1, -2) @ z['R'][:, j]
        np.savez_compressed(OUT / (name+'.npz'), **z)
        dump(OUT / (name+'-parameters.json'), dict(raw=raw.tolist(), parameters_deg=np.degrees(a.numpy()).tolist()))
        return z


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'protocol.json').exists()
    paths = [Path(__file__), ROOT/'experiments/salvage_walk_visible_contact.py',
             ROOT/'experiments/salvage_walk_visibility.py', ROOT/'experiments/head_mask_raster.cpp',
             ROOT/'experiments/out/salvage_head_structure/raster.dylib', RIG/'rig_data.npz',
             RIG/'rigged.glb', REGIONS,
             ROOT/'runs/salvage-conditioned-tumble/rig/turnaround/cameras.json']
    dump(OUT/'protocol.json', dict(
        hypothesis='Separate objective bias and 2D depth ambiguity using exact rendered observations of a known feasible arm trajectory on the same character.',
        path='Synthetic calibration for video reconstruction. Saved SkinTokens rig with existing crotch weight patch; local CPU only. No GPU/fal/SkinTokens generation.',
        fixed='Rest body and shoulders, existing skin/camera, same four arm DOFs and 17 cubic spline controls as the failed fit. Only arm chains move.',
        truth='One deterministic modest opposite swing with ~31.5deg abduction. Within the exact fitting family. Actual distal/body crossing audit must pass before fitting. Upperarm folds reported separately.',
        observations='Exact full-scene visible hand centroids at native 1280x720 coordinates from 640x360 depth masks. Identity/camera exact; no noise. Frame%4==2 excluded. Full masks saved for evaluation, not fit.',
        trials=['truth_start_full: correct initialization, original complete objective',
                'perturbed_full: deterministic incorrect initialization, original complete objective',
                'perturbed_image: same incorrect initialization, source term only; diagnostic ablation of all contact/action priors'],
        budget='Each exactly 500 Adam steps lr=.02 CPUfloat64. Visibility/contact refresh every20steps. No sweep; no second initialization. Same source weights 1/.6.',
        metrics='Known 3D wrist/elbow position, arm global rotation, arm surface RMS; visible fit/excluded error, missing targets and hand-mask IoU. Actual triangle crossings on253 SLERP/FK samples; head/boot preservation.',
        criteria=dict(recovery_joint_rms_fraction_diagonal=.01, recovery_rotation_mean_deg=5,
                      excluded_visible_mean_px=2, missing_targets=0, distal_crossings=0,
                      truth_start_joint_rms_fraction_diagonal=.005),
        limits='One easy arm control, static body, known camera/labels, within-model motion. Not walking, detector, arbitrary poses, full collision/containment or generalization validation. Loop and engine export not tested.',
        hashes={str(p.relative_to(ROOT)): sha(p) for p in paths}))
    c = Control()
    phase = np.linspace(0, 2*np.pi, N)
    raw = np.zeros((N, 2, 4))
    raw[:, 0, 0] = .18*np.sin(phase)
    raw[:, 1, 0] = -.18*np.sin(phase)
    raw[:, :, 1] = np.arctanh((.55-.45)/.42)
    raw[:, :, 2] = np.arctanh((.22-.26)/.26)
    raw[:, 0, 3] = .06*np.cos(phase)
    raw[:, 1, 3] = -.06*np.cos(phase)
    truth = c.save('truth', raw)
    initial = raw + np.array([[.24, -.30, .20, .22], [-.20, -.30, -.15, -.22]])[None]
    c.save('initial', initial)
    V = vertices(c.r, truth)
    centers, areas = c.raster.centers(V)
    masks = np.stack([c.raster.render(v) for v in V])
    np.savez_compressed(OUT/'truth-masks.npz', masks=masks, centers=centers, areas=areas)
    obs = [dict(frame=t, side=s, uv=centers[t, s].tolist(), pixels=int(areas[t, s]),
                split='heldout' if t%4==2 else 'fit')
           for t in range(T) for s in range(2) if areas[t, s]>0]
    dump(OUT/'observations.json', obs)
    dump(OUT/'source-coverage.json', dict(visible_frames=(areas>0).sum(0).tolist(), total=T))
    dense(['truth', 'initial'])
    print('Prepared', len(obs), 'visible observations', flush=True)


def fit():
    audit = json.loads((OUT/'triangle-audit.json').read_text())
    assert all(s['distal_pair_samples']==0 for s in audit['truth']['summary'].values()), 'Truth must pass crossing audit first'
    c = Control()
    obs = [o for o in json.loads((OUT/'observations.json').read_text()) if o['split']=='fit']
    ti = torch.tensor([o['frame'] for o in obs]); si = torch.tensor([o['side'] for o in obs])
    target = torch.tensor([o['uv'] for o in obs]); conf = torch.tensor([1 if o['side']==0 else .6 for o in obs])
    bodyfaces = c.r.faces[np.load(REGIONS)['body_faces']]
    for name, seed, image_only in [('truth_start_full', 'truth', False),
                                    ('perturbed_full', 'initial', False),
                                    ('perturbed_image', 'initial', True)]:
        assert not (OUT/(name+'.npz')).exists()
        raw = torch.nn.Parameter(torch.tensor(json.loads((OUT/(seed+'-parameters.json')).read_text())['raw']))
        # Match the tested fitter: body proxy comes from this trial's initializer.
        body_seed = dict(np.load(OUT/(seed+'.npz')))
        tri = vertices(c.r, body_seed)[:, bodyfaces]
        norm = np.cross(tri[:, :, 1]-tri[:, :, 0], tri[:, :, 2]-tri[:, :, 0])
        norm /= np.maximum(np.linalg.norm(norm, axis=-1, keepdims=True), 1e-12)
        trees = [cKDTree(tr.mean(1)) for tr in tri]
        opt = torch.optim.Adam([raw], lr=.02)
        trace = []
        for step in range(501):
            opt.zero_grad(); G, P, a = c.motion(raw)
            points = c.m.skin(G, P, c.cf[c.ids], c.wt[c.ids])
            full = c.m.project(c.m.skin(G, P, c.hc, c.hw))
            if step%20==0:
                with torch.no_grad():
                    V = vertices(c.r, dict(R=G.numpy(), position=P.numpy()))
                    visible, areas = c.raster.centers(V)
                    offset = torch.tensor(np.nan_to_num(visible-full.numpy()))
                nn, closest = [], []
                for t, pts in enumerate(points.detach().numpy()):
                    _, ix = trees[t].query(pts, k=32)
                    cp = trimesh.triangles.closest_point(tri[t, ix.reshape(-1)], np.repeat(pts, 32, axis=0)).reshape(len(pts), 32, 3)
                    best = np.linalg.norm(cp-pts[:, None], axis=-1).argmin(1)
                    closest.append(cp[np.arange(len(pts)), best])
                    nn.append(norm[t, ix[np.arange(len(pts)), best]])
                contacts = torch.tensor(np.stack(closest)); normal = torch.tensor(np.stack(nn))
            uv = full+offset
            d = ((points-contacts)*normal).sum(-1)
            pen = torch.relu(.003-d)/.015
            parts = dict(source=(((uv[ti, si]-target)/20).square().mean(-1)*conf).mean(),
                         clearance=8*pen.square().mean()+2*pen.amax().square(),
                         opposition=.4*(a[:, :, 0].sum(1)/.4).square().mean(),
                         relaxed=.12*((a[:, :, 1]-.2)/.2).square().mean(),
                         elbow=.03*((a[:, :, 2]-.26)/.26).square().mean(),
                         yaw=.15*(a[:, :, 3]/.5).square().mean(),
                         smooth=.1*(torch.diff(a, n=2, dim=0)/.05).square().mean())
            loss = parts['source'] if image_only else sum(parts.values())
            assert torch.isfinite(loss)
            if step%100==0:
                trace.append(dict(step=step, total=float(loss.detach()),
                                  signed_distance_min=float(d.min().detach()),
                                  negative_signed_samples=int((d<0).sum().detach()),
                                  missing= int((areas==0).sum()),
                                  **{k:float(v.detach()) for k,v in parts.items()}))
                print(name, trace[-1], flush=True)
            if step==500:
                break
            loss.backward(); opt.step()
        c.save(name, raw.detach().numpy())
        dump(OUT/(name+'-fit.json'), dict(trace=trace, steps=500, image_only=image_only))
    evaluate()
    dense(VARIANTS)


def dense(names):
    c = Control(); q = np.linspace(0, T-1, 253); cache = {}
    for name in names:
        z = dict(np.load(OUT/(name+'.npz')))
        L = np.stack([Slerp(np.arange(T), Rotation.from_matrix(z['local'][:, j]))(q).as_matrix() for j in range(22)], 1)
        G, P = [], []
        for j, p in enumerate(c.r.parents):
            if p<0:
                G.append(L[:, j]); P.append(np.repeat(c.r.heads[j][None], len(q), axis=0))
            else:
                G.append(G[p] @ L[:, j]); P.append(P[p]+np.einsum('tab,b->ta', G[p], c.r.heads[j]-c.r.heads[p]))
        G, P = np.stack(G, 1), np.stack(P, 1)
        assert abs(P[::4]-z['position']).max()<1e-10
        cache[name+'_R'], cache[name+'_P'] = G, P
    # Preparation audit is retained separately before replacing with the final complete set.
    np.savez_compressed(OUT/'dense-motion.npz', times=q, **cache)


def evaluate():
    c = Control(); truth = dict(np.load(OUT/'truth.npz')); Vt = vertices(c.r, truth)
    targets = np.load(OUT/'truth-masks.npz'); target_masks = targets['masks']; area = targets['areas']
    obs = json.loads((OUT/'observations.json').read_text()); out = {}
    diag = float(np.linalg.norm(np.ptp(c.r.verts_arm, axis=0)))
    for name in VARIANTS:
        z = dict(np.load(OUT/(name+'.npz'))); V = vertices(c.r, z)
        centers, ar = c.raster.centers(V); masks = np.stack([c.raster.render(v) for v in V])
        sides = {}
        for s, (joints, bones) in enumerate([([14,15],[13,14,15]), ([20,21],[19,20,21])]):
            joint = np.linalg.norm(z['position'][:, joints]-truth['position'][:, joints], axis=-1)
            angles = np.degrees(Rotation.from_matrix((z['R'][:, bones] @ truth['R'][:, bones].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude())
            surface = np.linalg.norm(V[:,np.isin(c.dom,bones)]-Vt[:,np.isin(c.dom,bones)],axis=-1)
            iou = []
            for t in range(T):
                a,b = target_masks[t]==s+1, masks[t]==s+1
                if a.any(): iou.append(float((a&b).sum()/(a|b).sum()))
            rows = {}
            for split in ['fit','heldout']:
                oo = [o for o in obs if o['side']==s and o['split']==split]
                errs = [np.linalg.norm(centers[o['frame'],s]-o['uv']) for o in oo if ar[o['frame'],s]>0]
                rows[split] = dict(n=len(oo), missing=sum(ar[o['frame'],s]==0 for o in oo),
                                   mean_px=float(np.mean(errs)) if errs else None,
                                   max_px=float(max(errs)) if errs else None)
                rows[split]['missing'] = int(rows[split]['missing'])
            sides[['near','far'][s]] = dict(joint_rms=float(np.sqrt(np.mean(joint**2))), joint_max=float(joint.max()),
                joint_rms_fraction_diagonal=float(np.sqrt(np.mean(joint**2))/diag),
                rotation_mean_deg=float(angles.mean()), rotation_max_deg=float(angles.max()),
                surface_rms=float(np.sqrt(np.mean(surface**2))), mask_iou_mean=float(np.mean(iou)) if iou else None, visible=rows)
        protected = dict(head=float(abs(V[:,c.dom==17]-Vt[:,c.dom==17]).max()),
                         boots=float(abs(V[:,np.isin(c.dom,[3,4,7,8])]-Vt[:,np.isin(c.dom,[3,4,7,8])]).max()))
        assert max(protected.values())==0
        out[name] = dict(sides=sides, protected_surface_max_error=protected)
    dump(OUT/'metrics.json', dict(rig_diagonal=diag, variants=out))
    print(json.dumps(out, indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare','fit','evaluate'])
    globals()[p.parse_args().stage]()
