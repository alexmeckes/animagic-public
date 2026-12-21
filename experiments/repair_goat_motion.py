"""Local goat polish: absolute mesh strain, support, and an authored stop.

This is an asset-specific repair experiment, not the default tracking pipeline.
It preserves recovered body motion until a declared terminal settling edit.
"""
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import paw_groups, runs, fk
from animagic.stages.fit import build_bvh
from animagic.stages.ik import IKModel, params_from_result
from animagic.stages.motion_quality import evaluate_mesh, load_baseline
from experiments.repair_goat import OUT, CONCEPT


def main():
    torch.set_num_threads(2)
    rig = load_rig(OUT/'rig_data.npz')
    motion = bvh.load(CONCEPT/'fit/anim.bvh')
    p, r = bvh.forward_kinematics(motion)
    order = [motion.index(n) for n in rig.bone_names]
    local, root = params_from_result(rig, r[:, order], p[:, order]-rig.heads)
    T, fps, scale = len(local), motion.fps, rig.diag
    # Explicit polish: settle into the recovered standing pose, then hold it.
    # This does not claim the source video supplied a clean stop.
    settle, hold = round(6*fps), round(6.75*fps)
    blend = np.clip((np.arange(T)-settle)/(hold-settle), 0, 1)
    blend = blend*blend*(3-2*blend)
    for b in range(rig.n_bones):
        q = Rotation.from_rotvec(local[:, b])
        target = Rotation.from_rotvec(local[hold:, b]).mean()
        local[:, b] = (q*Rotation.from_rotvec((q.inv()*target).as_rotvec()*blend[:, None])).as_rotvec()
    root = root*(1-blend[:, None])+np.median(root[hold:], axis=0)*blend[:, None]
    R, t = fk(rig, local, root)
    original = motion_vertices(rig, R, t)
    groups = paw_groups(rig)
    leg_ids = sorted(set(b for g in groups for b in g['bones']))
    ids = np.unique(np.concatenate([g['collision_idx'] for g in groups]))
    index = {int(v): i for i, v in enumerate(ids)}
    cam = PinholeCamera.from_blender(json.loads(Path('runs/goat-fresh/rig/turnaround/cameras.json').read_text())['cameras']['side_high'])
    model = IKModel(rig, cam, ids)
    edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[np.isin(edges, ids).all(1)]
    lengths = np.linalg.norm(rig.verts_world[edges[:, 0]]-rig.verts_world[edges[:, 1]], axis=1)
    edges, lengths = edges[lengths > scale*1e-6], lengths[lengths > scale*1e-6]
    edge = torch.tensor([[index[int(a)], index[int(b)]] for a, b in edges])
    lengths = torch.tensor(lengths)
    fixed, rt = torch.tensor(local), torch.tensor(root)
    seed = torch.tensor(original[:, ids])
    frame_map = torch.tensor(np.minimum(np.arange(T), hold))
    delta = torch.zeros((hold+1, len(leg_ids), 3), dtype=torch.float64, requires_grad=True)
    lift = torch.zeros(hold+1, dtype=torch.float64, requires_grad=True)
    up = torch.tensor(np.linalg.solve(rig.arm_world[:3, :3], [0, 0, scale]))
    floor = float(rig.verts_world[:, 2].min())
    contacts = []
    intervals = []
    for g in groups:
        sole = g['vert_idx']
        sole = sole[rig.verts_world[sole, 2] < rig.verts_world[sole, 2].min()+.006*scale]
        si = [index[int(v)] for v in sole if int(v) in index]
        if not si:
            continue
        center = original[:, sole].mean(1)
        low = original[:, sole, 2].min(1)
        stance = low < floor+.02*scale
        for a, b in runs(stance):
            if b-a < round(.15*fps):
                stance[a:b] = False
        stance[hold:] = True
        target = center[:, :2].copy()
        for a, b in runs(stance):
            target[a:b] = np.median(center[a:b, :2], axis=0)
        contacts.append((si, torch.tensor(stance), torch.tensor(target)))
        intervals.append({'bone': rig.bone_names[g['bone']], 'intervals': [[int(a), int(b)] for a, b in runs(stance)]})
    opt = torch.optim.Adam([delta, lift], lr=.01)
    start = time.monotonic()

    def pose():
        corr = .5*torch.tanh(delta)[frame_map]
        aa = fixed.clone(); aa[:, leg_ids] += corr
        height = .08*torch.tanh(lift)[frame_map]
        return aa, rt+height[:, None]*up, corr

    def closure():
        opt.zero_grad()
        aa, rr, corr = pose()
        _, v, _, _ = model(aa, rr)
        loss = 100*((v-seed)/scale).square().mean()+.2*corr.square().mean()
        edge_length = (v[:, edge[:, 0]]-v[:, edge[:, 1]]).norm(dim=-1)
        strain = torch.relu((edge_length/lengths-1).abs()-.20).square()
        loss += 20*strain.mean()+20*strain.topk(max(1, strain.shape[1]//20), dim=1).values.mean()
        loss += 50000*(torch.relu(floor+.0003*scale-v[:, :, 2].min(1).values)/scale).square().mean()
        loss += 5*(aa[2:]-2*aa[1:-1]+aa[:-2]).square().mean()
        loss += 100*((rr[2:]-2*rr[1:-1]+rr[:-2])/scale).square().mean()
        for si, planted, target in contacts:
            foot = v[:, si]
            loss += 3000*((foot[planted].mean(1)[:, :2]-target[planted])/scale).square().mean()
            loss += 3000*((foot[planted, :, 2]-floor)/scale).square().mean()
        loss.backward()
        return loss

    for i in range(160):
        loss = closure(); opt.step()
        if i % 40 == 0:
            print('repair', i, float(loss.detach()), flush=True)
    opt = torch.optim.LBFGS([delta, lift], lr=.5, max_iter=60, line_search_fn='strong_wolfe')
    opt.step(closure)
    aa, rr, _ = pose()
    R, trans = fk(rig, aa.detach().numpy(), rr.detach().numpy())
    vertices = motion_vertices(rig, R, trans)
    bvh.write(build_bvh(rig, R, trans, fps), OUT/'constraint_trial.bvh')
    vcache.save(OUT/'constraint_trial_bake.npz', vertices, rig.faces, fps=fps, up='z')
    report = {'seconds': time.monotonic()-start, 'authored_settle_seconds': [settle/fps, hold/fps],
              'contacts': intervals, 'body_motion': 'recovered body rotations preserved until authored settle',
              'before': evaluate_mesh(rig, load_baseline(rig, CONCEPT/'fit/anim.bvh'), playback='one-shot'),
              'after': evaluate_mesh(rig, vcache.load(OUT/'constraint_trial_bake.npz'), playback='one-shot')}
    (OUT/'constraint_trial_report.json').write_text(json.dumps(report, indent=2))
    print('complete', report['seconds'], report['after']['failed_checks'], flush=True)


if __name__ == '__main__':
    main()
