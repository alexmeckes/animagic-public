"""Walking-specific completion experiment for the poorly observed raccoon legs.

Uses the existing solved clip and its visible-side stride, with an explicit alternating
walk assumption. It is a diagnostic candidate, not a global solver default or measured
ground-truth recovery. The original animation remains untouched.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic import bvh, vcache
from animagic.config import Settings
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.fit import build_bvh
from animagic.stages.ik import IKModel, params_from_result


def basis(t, period):
    w = 2*np.pi*np.asarray(t)/period
    return np.stack([np.ones_like(w), np.sin(w), np.cos(w), np.sin(2*w), np.cos(2*w)], axis=-1)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def fk(rig, local, root):
    L = Rotation.from_rotvec(local.reshape(-1, 3)).as_matrix().reshape(*local.shape[:2], 3, 3)
    D, P = np.empty_like(L), np.empty_like(local)
    for b, p in enumerate(rig.parents):
        if p < 0:
            D[:, b] = L[:, b]
            P[:, b] = rig.heads[b] + root
        else:
            D[:, b] = D[:, p] @ L[:, b]
            P[:, b] = P[:, p] + np.einsum('tij,j->ti', D[:, p], rig.heads[b]-rig.heads[p])
    return D, P-rig.heads


def ground_far_feet(rig, local, root_t, chains, alpha, cam):
    """Fit only the two completed leg chains to the floor and short planted-foot anchors."""
    far_ids = [b for _, _, chain in chains for b in chain]
    groups = [np.flatnonzero(rig.weights.argmax(1) == far[-1]) for _, _, far in chains]
    ix = np.concatenate(groups)
    model = IKModel(rig, cam, ix)
    fixed = torch.tensor(local, dtype=torch.float64)
    delta = torch.zeros((len(local), len(far_ids), 3), dtype=torch.float64, requires_grad=True)
    rt = torch.tensor(root_t, dtype=torch.float64)
    blend = torch.tensor(alpha[:, None, None], dtype=torch.float64)
    active = torch.tensor(alpha > 0.999)
    with torch.no_grad():
        _, seed, _, _ = model(fixed, rt)
    floor = float(rig.verts_world[:, 2].min())
    targets = []
    offset = 0
    for group, (_, _, far) in zip(groups, chains):
        sl = slice(offset, offset+len(group)); offset += len(group)
        foot = seed[:, sl].numpy(); center = foot.mean(1); lowest = foot[:, :, 2].min(1)
        # In this straight walk, a planted foot travels backward relative to the moving body.
        rel_y = center[:, 1]-rig.arm_to_world(rig.heads[0]+root_t)[:, 1]
        stance = (np.gradient(rel_y) > 0) & (lowest < np.percentile(lowest[alpha > .999], 50)) & (alpha > .999)
        target = center.copy(); mask = np.zeros(len(local), bool)
        start = 0
        while start < len(local):
            end = start+1
            if stance[start]:
                while end < len(local) and stance[end]: end += 1
                if end-start >= 3:
                    target[start:end, :2] = np.median(center[start:end, :2], axis=0)
                    mask[start:end] = True
            start = end
        parent = int(rig.parents[far[0]])
        margin = abs(float(rig.verts_arm[group, 0].mean()-rig.heads[parent, 0]))*.4
        targets.append((sl, torch.tensor(target, dtype=torch.float64), torch.tensor(mask), seed[:, sl].mean(1), parent, margin))
    opt = torch.optim.Adam([delta], lr=.018)
    for _ in range(240):
        opt.zero_grad()
        pose = fixed.clone(); pose[:, far_ids] = fixed[:, far_ids]+delta*blend
        _, v, rotations, pivots = model(pose, rt)
        loss = .1*delta.square().mean()+3*delta[:, :, 1:].square().mean() \
            +.25*(delta[2:]-2*delta[1:-1]+delta[:-2]).square().mean()
        loss = loss+3000*(torch.relu(floor-v[active, :, 2])/rig.diag).square().mean()
        for sl, target, mask, prior_center, parent, margin in targets:
            center = v[:, sl].mean(1)
            arm_center = (center-model.A_t) @ torch.linalg.inv(model.A_rot).T
            body_center = torch.einsum('tji,tj->ti', rotations[:, parent], arm_center-pivots[:, parent])
            loss = loss+3000*(torch.relu(body_center[active, 0]+margin)/rig.diag).square().mean()
            lowest = v[:, sl, 2].min(1).values
            loss = loss+3000*(torch.relu(floor-lowest[active])/rig.diag).square().mean()
            loss = loss+2000*((center[active, 0]-prior_center[active, 0])/rig.diag).square().mean()
            loss = loss+500*((center[active, 1]-prior_center[active, 1])/rig.diag).square().mean()
            if mask.any():
                loss = loss+1000*((center[mask, :2]-target[mask, :2])/rig.diag).square().mean()
                loss = loss+300*((lowest[mask]-floor)/rig.diag).square().mean()
        loss.backward(); opt.step()
    result = local.copy()
    result[:, far_ids] += delta.detach().numpy()*alpha[:, None, None]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args()
    root = Path('runs/raccoon-fresh')
    src = next((root/'concepts').glob('*/summary.json'))
    summary = json.loads(src.read_text())
    rig = load_rig(root/'rig/rig_data.npz')
    original = bvh.load(summary['export']['bvh'])
    P, D = bvh.forward_kinematics(original)
    ids = [next(i for i, j in enumerate(original.joints) if j.name == n) for n in rig.bone_names]
    P, D = P[:, ids], D[:, ids]
    local, root_t = params_from_result(rig, D, P-rig.heads)
    T, fps = len(P), original.fps
    t = np.arange(T)
    # Confirmed on this rig: positive X is camera-facing; both pairs have a common spine parent.
    chains = [('hind', [f'bone_{i}' for i in range(26, 31)], [f'bone_{i}' for i in range(31, 36)]),
              ('front', [f'bone_{i}' for i in range(16, 21)], [f'bone_{i}' for i in range(21, 26)])]
    chains = [(label, [rig.bone_names.index(n) for n in near], [rig.bone_names.index(n) for n in far])
              for label, near, far in chains]
    train = np.arange(round(0.5*fps), round(4.5*fps))
    signals = np.stack([P[train, near[-1], 1]-P[train, 0, 1] for _, near, _ in chains], axis=1)
    def objective(period):
        X = basis(train, period)
        return float(np.square(X @ np.linalg.lstsq(X, signals, rcond=None)[0]-signals).mean())
    period = float(minimize_scalar(objective, bounds=(20, 40), method='bounded').x)
    candidate = local.copy()
    # Blend in after the known neutral first frame and back to the original as walking stops.
    alpha = smoothstep(t/(0.25*fps))*(1-smoothstep((t/fps-4.6)/0.8))
    X, shifted = basis(train, period), basis(t+period/2, period)
    tracks = np.load(src.parent/'track/clip_00/tracks.npz')
    dominant = rig.weights[tracks['vert_idx']].argmax(1)
    report = {'period_frames': period, 'stride_seconds': period/fps,
              'assumption': 'alternating walking gait, ending at five seconds; no independent evidence for fully hidden motion',
              'chains': {}, 'production_default_changed': False}
    for label, near, far in chains:
        assert rig.parents[near[0]] == rig.parents[far[0]]
        for n, f in zip(near, far):
            # Rotations are axial vectors: reflection S=diag(-1,1,1) maps omega to det(S)*S*omega.
            target = (shifted @ np.linalg.lstsq(X, local[train, n], rcond=None)[0])*[1, -1, -1]
            candidate[:, f] = (1-alpha[:, None])*local[:, f] + alpha[:, None]*target
        qn, qf = np.isin(dominant, near), np.isin(dominant, far)
        report['chains'][label] = {'near': [rig.bone_names[i] for i in near], 'far': [rig.bone_names[i] for i in far],
                                   'near_visible_fraction': float(tracks['visibility'][:120, qn].mean()),
                                   'far_visible_fraction': float(tracks['visibility'][:120, qf].mean())}
    camera_data = json.loads((root/'rig/turnaround/cameras.json').read_text())
    camera = PinholeCamera.from_blender(camera_data['cameras']['side_high'])
    candidate = ground_far_feet(rig, candidate, root_t, chains, alpha, camera)
    report['contact_correction'] = 'floor, body-side constraints and short foot-plant anchors; only the two far leg chains are optimized'
    Dc, tc = fk(rig, candidate, root_t)
    out = Path('experiments/out/far_legs'); out.mkdir(parents=True, exist_ok=True)
    dest = out/'walking_completion.bvh'
    bvh.write(build_bvh(rig, Dc, tc, fps), dest)
    # Use the actual rig offsets for both candidates (BVH text offsets are rounded).
    Db, tb = fk(rig, local, root_t)
    vb, vc = motion_vertices(rig, Db, tb), motion_vertices(rig, Dc, tc)
    vcache.save(out/'candidate.npz', vc, rig.faces, fps=fps, up='z')
    for label, near, far in chains:
        for key, v in [('before', vb), ('candidate', vc)]:
            feet = []
            for foot in [near[-1], far[-1]]:
                ix = np.flatnonzero(rig.weights.argmax(1) == foot)
                feet.append(v[train][:, ix].mean(1)-rig.arm_to_world(P[train, 0]))
            parent = int(rig.parents[far[0]])
            far_arm = rig.world_to_arm(v[train][:, ix].mean(1))-P[train, parent]
            body_lateral = np.einsum('tji,tj->ti', D[train, parent], far_arm)[:, 0]
            report['chains'][label][key] = {'phase': float(np.corrcoef(feet[0][:, 1], feet[1][:, 1])[0, 1]),
                                           'near_swing': float(np.ptp(feet[0][:, 1])),
                                           'far_swing': float(np.ptp(feet[1][:, 1])),
                                           'far_lateral_swing': float(np.ptp(feet[1][:, 0])),
                                           'far_crosses_midline_fraction': float((body_lateral > 0).mean()),
                                           'far_body_lateral_max': float(body_lateral.max()),
                                           'far_lowest_z': float(v[train][:, ix, 2].min())}
    far_ids = [b for _, _, chain in chains for b in chain]
    unchanged = [b for b in range(rig.n_bones) if b not in far_ids]
    report['max_unchanged_bone_rotation_difference'] = float(np.abs(Dc[:, unchanged]-D[:, unchanged]).max())
    report['max_post_stop_position_difference'] = float(np.abs(vc[t/fps >= 5.4]-vb[t/fps >= 5.4]).max())
    assert report['max_unchanged_bone_rotation_difference'] < 1e-10
    assert report['max_post_stop_position_difference'] < 1e-8
    (out/'results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if args.no_render:
        return
    cj = json.loads(Path('experiments/out/fresh_raccoon/review/review_cameras.json').read_text())
    side = json.loads(json.dumps(cj['cameras']['side_high']))
    M = np.asarray(side['matrix_world']); center = (rig.verts_world.min(0)+rig.verts_world.max(0))/2
    Rz = Rotation.from_euler('z', np.pi).as_matrix()
    M[:3, :3] = Rz @ M[:3, :3]; M[:3, 3] = center+Rz@(M[:3, 3]-center)
    side['matrix_world'] = M.tolist(); side['location'] = M[:3, 3].tolist()
    cj['cameras']['opposite'] = side
    cameras = out/'cameras.json'; cameras.write_text(json.dumps(cj, indent=2))
    exports = {}
    for view in ['front', 'opposite']:
        for label, file in [('before', Path(summary['export']['bvh'])), ('candidate', dest)]:
            folder = out/label/view
            exports[f'{label}/{view}'] = export_skeletal(Settings(preview_size=640), root/'rig/rigged.glb', file, folder,
                                                        camera_json=cameras, camera_view=view, follow_root=True,
                                                        bake_npz=folder/'bake.npz', log_dir=folder/'logs')
    (out/'exports.json').write_text(json.dumps(exports, indent=2))
    banner = Image.new('RGBA', (1280, 720), (0, 0, 0, 0)); draw = ImageDraw.Draw(banner)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 22)
    for row, view in enumerate(['Front view', 'Previously hidden side']):
        for col, label in enumerate(['Original', 'Walking completion candidate']):
            x, y = col*640, row*360
            draw.rectangle((x, y, x+639, y+55), fill='#19202a')
            draw.text((x+12, y+3), label, font=font, fill='white')
            draw.text((x+12, y+29), view, font=font, fill='white')
    banner.save(out/'labels.png')
    cmd = ['ffmpeg', '-v', 'error', '-y']
    for view in ['front', 'opposite']:
        for label in ['before', 'candidate']:
            cmd += ['-i', str(out/label/view/'preview.mp4')]
    cmd += ['-i', str(out/'labels.png'), '-filter_complex',
            '[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|640_0|0_360|640_360[grid];[grid][4:v]overlay=0:0[out]',
            '-map', '[out]', '-an', '-c:v', 'libx264', '-crf', '18', str(out/'comparison.mp4')]
    subprocess.run(cmd, check=True)
    print(out/'comparison.mp4', flush=True)


if __name__ == '__main__':
    main()
