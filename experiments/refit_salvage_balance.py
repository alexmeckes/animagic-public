"""Local upright/body-support trial on the saved Salvage run; no provider calls.

Keeps the guided arm articulation, forward stride and source head orientation.
Support is inferred from the source sole height, not ground-truth contacts or
a physical center-of-mass model. Outputs remain diagnostic until reviewed.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.fit import build_bvh
from animagic.stages.ik import IKModel, axis_angle_to_matrix, params_from_result
from animagic.stages.motion_quality import check_export, sha256

PILOT = Path('experiments/out/salvage_run_pilot')
CHAR = Path('runs/salvage-pear')
SOURCE = PILOT/'arm_refit_hinge'
OUT = PILOT/'balance_refit_guarded'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def roll(R):
    return np.degrees(np.arctan2(R[..., 0, 2], R[..., 2, 2]))


def main():
    torch.set_num_threads(2)
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    rig = load_rig(CHAR/'rig/rig_data.npz')
    src = np.load(SOURCE/'solve.npz')
    oldR, oldt, fps = src['R'], src['t'], float(src['fps'])
    T = len(oldR)
    local, root = params_from_result(rig, oldR, oldt)
    oldv = motion_vertices(rig, oldR, oldt)
    names = rig.bone_names
    torso = [names.index(n) for n in ['Hip', 'Waist', 'Spine01', 'Spine02']]
    head = names.index('Head')
    legs = [names.index(s+n) for s in 'LR' for n in ['_Thigh', '_Calf', '_Foot']]
    editable = torso+legs
    # Restrict torso edits to lateral roll; allow small three-axis leg changes
    # so upright correction does not rotate planted feet around the hip.
    limits = np.radians([[0, 22, 0]]+[[0, 12, 0]]*3+[[12, 25, 12]]*6)
    limb_groups = []
    arms = []
    for s in 'LR':
        group = {names.index(s+'_Upperarm')}
        for b, parent in enumerate(rig.parents):
            if parent in group:
                group.add(b)
        arms += sorted(group)
        leg = {names.index(s+'_Thigh')}
        for b, parent in enumerate(rig.parents):
            if parent in leg:
                leg.add(b)
        limb_groups.append(np.flatnonzero(np.isin(rig.weights.argmax(1), list(leg))))
    soles = []
    floor = float(rig.verts_world[:, 2].min())
    for ids in limb_groups:
        sole = ids[rig.verts_world[ids, 2] < rig.verts_world[ids, 2].min()+.006*rig.diag]
        if len(sole) < 3:
            raise ValueError('Insufficient sole surface')
        soles.append(sole)
    cdir = next((CHAR/'concepts').glob('*'))
    tracks = dict(np.load(cdir/'track/clip_00/tracks.npz'))
    cols = np.flatnonzero(~np.isin(rig.weights[tracks['vert_idx']].argmax(1), arms))
    # Sample all leg regions for floor checks, and retain every sole vertex.
    floor_ids = np.unique(np.concatenate([a[::max(1, len(a)//240)] for a in limb_groups]+soles))
    edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]],
                                              rig.faces[:, [2, 0]]]), axis=1), axis=0)
    leg_vertices = np.unique(np.concatenate(limb_groups))
    # Include the attachment boundary as well as the full leg surface.
    edges = edges[np.isin(edges, leg_vertices).any(1)]
    rest_length = np.linalg.norm(rig.verts_world[edges[:, 0]]-rig.verts_world[edges[:, 1]], axis=-1)
    keep = rest_length > rig.diag*1e-6
    edges, rest_length = edges[keep], rest_length[keep]
    old_strain = np.abs(np.linalg.norm(oldv[:, edges[:, 0]]-oldv[:, edges[:, 1]], axis=-1)/rest_length-1)
    ids = np.unique(np.r_[tracks['vert_idx'][cols], floor_ids, edges.ravel()])
    lookup = {int(v): i for i, v in enumerate(ids)}
    tc = torch.tensor([lookup[int(i)] for i in tracks['vert_idx'][cols]])
    fc = torch.tensor([lookup[int(i)] for i in floor_ids])
    sc = [torch.tensor([lookup[int(i)] for i in a]) for a in soles]
    ec = torch.tensor([[lookup[int(a)], lookup[int(b)]] for a, b in edges])
    rest_length = torch.tensor(rest_length)
    old_strain = torch.tensor(old_strain)
    camera = json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']
    cam = PinholeCamera.from_blender(camera)
    model = IKModel(rig, cam, ids)
    fixed = torch.tensor(Rotation.from_rotvec(local.reshape(-1, 3)).as_matrix().reshape(T, rig.n_bones, 3, 3))
    source_head = torch.tensor(oldR[:, head])
    target = torch.tensor(tracks['tracks'][:, cols], dtype=torch.float64)
    valid = (tracks['visibility'][:, cols] >= .5) & tracks['observation_mask'][:, cols]
    valid[:round(fps)] = False
    vis = torch.tensor(valid, dtype=torch.float64)
    targets, support = [], []
    for a in soles:
        target_sole = oldv[:, a].copy()
        low = target_sole[:, :, 2].min(1)
        # Preserve the complete moving sole shape, lifting only penetrated frames.
        target_sole[:, :, 2] += np.maximum(floor-low, 0)[:, None]
        targets.append(torch.tensor(target_sole))
        support.append(np.clip((floor+.025*rig.diag-low)/(.025*rig.diag), 0, 1))
    sup = torch.tensor(np.stack(support, 1))
    old_roll = roll(oldR[:, torso])
    # Remove steady lateral bias, retain alternating sway up to six degrees.
    target_roll = np.clip(old_roll-np.mean(old_roll[round(fps):], axis=0), -6, 6)
    target_roll = torch.tensor(np.radians(target_roll))
    old_pitch = torch.tensor(np.arctan2(oldR[:, torso, 1, 2], oldR[:, torso, 2, 2]))
    ease = np.clip((np.arange(T)/fps-.25)/.75, 0, 1)
    ease = torch.tensor(ease*ease*(3-2*ease))
    raw = torch.zeros((T, len(editable), 3), dtype=torch.float64, requires_grad=True)
    shift = torch.zeros((T, 3), dtype=torch.float64, requires_grad=True)
    lim = torch.tensor(limits)
    root0 = torch.tensor(root)

    def pose():
        correction = torch.tanh(raw)*lim*ease[:, None, None]
        changes = axis_angle_to_matrix(correction)
        updates = {b: changes[:, j]@fixed[:, b] for j, b in enumerate(editable)}
        rt = root0 + torch.tanh(shift)*torch.tensor([.025, 0., .035])*ease[:, None]
        D, P = [], []
        for b, parent in enumerate(rig.parents):
            L = updates.get(b, fixed[:, b])
            if parent < 0:
                D.append(L)
                P.append(model.heads[b]+rt)
            else:
                D.append(source_head if b == head else D[parent]@L)
                P.append(torch.einsum('tij,j->ti', D[parent], model.heads[b]-model.heads[parent])+P[parent])
        D, P = torch.stack(D, 1), torch.stack(P, 1)
        moved = torch.einsum('tnkij,nkj->tnki', D[:, model.bidx], model.rest[:, None]-model.heads[model.bidx])+P[:, model.bidx]
        v = (model.wk[None, :, :, None]*moved).sum(2)@model.A_rot.T+model.A_t
        c = v@model.R_wc.T+model.t_wc
        z = (-c[:, :, 2]).clamp_min(1e-6)
        px = torch.stack([model.cx+model.f*c[:, :, 0]/z, model.cy-model.f*c[:, :, 1]/z], -1)
        return D, P, v, px, correction, rt

    opt = torch.optim.Adam([raw, shift], lr=.035)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 260, eta_min=.002)
    for step in range(260):
        opt.zero_grad()
        D, P, v, px, correction, rt = pose()
        err = torch.nn.functional.huber_loss(px[:, tc], target, reduction='none', delta=5).sum(-1)
        reproj = (err*vis).sum()/vis.sum().clamp_min(1)/580
        angles = torch.atan2(D[:, torso, 0, 2], D[:, torso, 2, 2])
        pitch = torch.atan2(D[:, torso, 1, 2], D[:, torso, 2, 2])
        upright = (angles[24:]-target_roll[24:]).square().mean()
        bias = angles[24:].mean(0).square().mean()
        feet = sum(((v[:, s]-t)/rig.diag).square().mean() for s, t in zip(sc, targets))/2
        penetration = (torch.relu(floor-v[:, fc, 2])/rig.diag).square().mean()
        length = torch.linalg.vector_norm(v[:, ec[:, 0]]-v[:, ec[:, 1]], dim=-1)
        added_strain = torch.relu(torch.abs(length/rest_length-1)-old_strain-.02)
        deformation = added_strain.square().topk(min(32, len(ec)), dim=1).values.mean()
        centers = torch.stack([v[:, s].mean(1) for s in sc], 1)
        lo, hi = centers[:, :, 0].min(1).values, centers[:, :, 0].max(1).values
        # Weak lateral pelvis-envelope proxy; flight frames do not vote.
        hipx = P[:, torso[0], 0]
        envelope = ((torch.relu(lo-.02*rig.diag-hipx)+torch.relu(hipx-hi-.02*rig.diag))/rig.diag).square()
        envelope = (envelope*sup.max(1).values).mean()
        smooth = (correction[2:]-2*correction[1:-1]+correction[:-2]).square().mean()
        smooth += ((rt[2:]-2*rt[1:-1]+rt[:-2])/rig.diag).square().mean()
        loss = reproj + 6*upright + 12*bias + 400*feet + 3000*penetration + 15*envelope
        loss += 35*deformation
        loss += 1.5*(pitch-old_pitch).square().mean() + 6*smooth + .05*correction.square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite balance fit')
        loss.backward()
        opt.step()
        scheduler.step()
        if step%65 == 0 or step == 259:
            print(step, 'loss', round(float(loss.detach()), 5), 'reproj', round(float(reproj.detach()), 5),
                  'roll median', round(float(torch.rad2deg(angles[24:, -1]).median().detach()), 2), flush=True)
    with torch.no_grad():
        D, P, v, px, correction, rt = pose()
    R, t = D.numpy(), P.numpy()-rig.heads
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError('Nonfinite output')
    bvh.write(build_bvh(rig, R, t, fps), OUT/'run.bvh')
    np.savez_compressed(OUT/'solve.npz', R=R, t=t, fps=fps, correction=correction.numpy())
    exported = export_skeletal(Settings(preview=False), CHAR/'rig/rigged.glb', OUT/'run.bvh', OUT,
                              preview=False, bake_npz=OUT/'bake.npz', log_dir=OUT)
    quality = check_export(Settings(), CHAR/'rig/rig_data.npz', {'glb': exported['out']}, OUT/'quality',
                           frames=T, fps=fps, playback='loop', expected=OUT/'bake.npz', baseline=SOURCE/'run.bvh')
    actual = vcache.load(OUT/'quality/glb_reimport.npz')['verts']
    baseline = vcache.load(SOURCE/'quality/glb_reimport.npz')['verts']
    def metrics(R, verts):
        out = {}
        for j in torso:
            ang = roll(R[:, j])[24:]
            out[names[j]] = {'median_roll_deg': float(np.median(ang)), 'mean_roll_deg': float(np.mean(ang)),
                            'peak_abs_roll_deg': float(np.max(np.abs(ang)))}
        camera_points = verts[:, tracks['vert_idx']]@cam.R_wc.T+cam.t_wc
        projected = np.stack([cam.cx+cam.f_px*camera_points[:, :, 0]/(-camera_points[:, :, 2]),
                              cam.cy-cam.f_px*camera_points[:, :, 1]/(-camera_points[:, :, 2])], -1)
        error = np.linalg.norm(projected-tracks['tracks'], axis=-1)
        trusted = (tracks['visibility']>=.5)&tracks['observation_mask']
        trusted[:24] = False
        out['trusted_all_median_px'] = float(np.median(error[trusted]))
        out['trusted_body_legs_median_px'] = float(np.median(error[:, cols][valid]))
        out['ground_penetration_pct_diag'] = float(max(0, floor-verts[:, :, 2].min())/rig.diag*100)
        out['soles'] = []
        for side, a, confidence in zip('LR', soles, support):
            c = verts[:, a].mean(1)
            low = verts[:, a, 2].min(1)
            stance = (confidence[1:]>.5)&(confidence[:-1]>.5)
            velocity = np.diff(c, axis=0)*fps
            # Compare lateral slip only. Forward foot travel is expected in place.
            out['soles'].append({'side': side, 'min_height': float(low.min()),
                'inferred_stance_lateral_speed_p95': float(np.percentile(np.abs(velocity[stance, 0]), 95)) if stance.any() else None,
                'source_path_rms_change': float(np.sqrt(np.mean((c-baseline[:, a].mean(1))**2)))})
        return out
    dump(OUT/'result.json', {'status': 'needs_review', 'seconds': time.monotonic()-started,
        'source_solve_sha256': sha256(SOURCE/'solve.npz'), 'source_asset_sha256': sha256(CHAR/'source.glb'),
        'scope': 'Pelvis, torso and leg correction; guided local arm articulation retained. No skin or provider changes.',
        'before': metrics(oldR, baseline), 'after': metrics(R, actual),
        'quality': str(quality['report']), 'export': str(exported['out']),
        'limitations': ['Upright target is a straight-run prior, not observed 3D motion.',
            'Sole heights infer contact confidence; pelvis envelope is not a physical COM model.',
            'Existing elbow skin deformation and full-take loop remain unresolved.']})
    print('Saved', OUT/'result.json', flush=True)


if __name__ == '__main__':
    main()
