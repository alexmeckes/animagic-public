"""Author a periodic run from the saved stride and solve moving-belt contacts."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
import torch

from animagic import bvh, vcache
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.contact_cleanup import fk
from animagic.stages.export import export_skeletal
from animagic.stages.fit import build_bvh
from animagic.stages.ik import IKModel, params_from_result
from animagic.stages.motion_quality import check_export
from animagic.stages.playback import seam_report
from experiments.repair_salvage_skin import OUT as SKIN, CHAR, MOTION, dump, strain_report

OUT = Path('experiments/out/salvage_run_pilot/repaired_cycle')


def fourier(n, harmonics):
    phase = np.arange(n)*2*np.pi/n
    return np.stack([np.ones(n)]+[f(k*phase) for k in range(1, harmonics+1) for f in [np.sin, np.cos]], 1)


def main(out_dir=OUT, skin_dir=SKIN):
    OUT, SKIN = Path(out_dir), Path(skin_dir)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    rig = load_rig(SKIN/'rig_data.npz')
    source = np.load(MOTION/'solve.npz')
    start, end, fps = 114, 142, 24
    R, t = source['R'][start:end], source['t'][start:end]
    local, root = params_from_result(rig, R, t)
    T = len(local)
    basis = fourier(T, 4)
    # Fit relative rotations, avoiding absolute axis-angle branch discontinuities.
    matrices = Rotation.from_rotvec(local.reshape(-1, 3)).as_matrix().reshape(T, rig.n_bones, 3, 3)
    relative = Rotation.from_matrix((matrices[0].transpose(0, 2, 1)[None]@matrices).reshape(-1, 3, 3)).as_rotvec().reshape(T, -1)
    smoothed = basis@np.linalg.lstsq(basis, relative, rcond=None)[0]
    matrices = matrices[0][None]@Rotation.from_rotvec(smoothed.reshape(-1, 3)).as_matrix().reshape(T, rig.n_bones, 3, 3)
    local = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(T, rig.n_bones, 3)
    root = basis@np.linalg.lstsq(basis, root, rcond=None)[0]
    R, t = fk(rig, local, root)
    seed = motion_vertices(rig, R, t)
    legs = [rig.bone_names.index(s+'_'+n) for s in 'LR' for n in ['Thigh', 'Calf', 'Foot']]
    floor = float(rig.verts_world[:, 2].min())
    soles, contacts, targets, centers, phases = [], [], [], [], []
    velocities = []
    for side in 'LR':
        bone = rig.bone_names.index(side+'_Foot')
        ids = np.flatnonzero((rig.weights[:, bone]>.7)&(rig.verts_world[:, 2]<floor+.008*rig.diag))
        if len(ids)<8:
            raise ValueError('Insufficient sole observations')
        soles.append(ids)
        c = seed[:, ids].mean(1); centers.append(c)
        velocity = (np.roll(c[:, 1], -1)-np.roll(c[:, 1], 1))/2*fps
        phase = int(np.argmax(velocity))
        distance = (np.arange(T)-phase+T//2)%T-T//2
        weight = 1-smoothstep(3, 6, np.abs(distance))
        stance = np.abs(distance)<=5
        slope = np.polyfit(distance[stance]/fps, c[stance, 1], 1)[0]
        velocities.append(slope)
        phases.append(phase); contacts.append(weight)
    belt = float(np.mean(velocities))
    for j, (c, phase) in enumerate(zip(centers, phases)):
        distance = (np.arange(T)-phase+T//2)%T-T//2
        target = c.copy()
        target[:, 0] = .105 if j == 0 else -.105
        target[:, 1] = np.mean(c[np.abs(distance)<=3, 1])+belt*distance/fps
        target[:, 2] = floor+np.mean(rig.verts_world[soles[j], 2]-floor)
        targets.append(torch.tensor(target))
    camera = json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']
    model = IKModel(rig, PinholeCamera.from_blender(camera), np.arange(len(rig.verts_world)))
    fixed, root0 = torch.tensor(local), torch.tensor(root)
    design = torch.tensor(fourier(T, 5))
    raw = torch.zeros((design.shape[1], len(legs), 3), dtype=torch.float64, requires_grad=True)
    height = torch.zeros((design.shape[1], 3), dtype=torch.float64, requires_grad=True)
    weights = [torch.tensor(c) for c in contacts]
    edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]]), axis=1), axis=0)
    active = np.isin(rig.weights.argmax(1), legs)
    edges = edges[active[edges].any(1)]
    length = np.linalg.norm(rig.verts_world[edges[:, 0]]-rig.verts_world[edges[:, 1]], axis=1)
    keep = length>rig.diag*1e-6; edges, length = torch.tensor(edges[keep]), torch.tensor(length[keep])
    old = torch.tensor(seed)
    opt = torch.optim.Adam([raw, height], lr=.018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 300, eta_min=.0008)

    def pose():
        delta = torch.einsum('tk,kbc->tbc', design, raw)
        aa = fixed.clone(); aa[:, legs] += delta
        rt = root0+(design@height)*torch.tensor([.1, 0., .1])
        px, v, D, P = model(aa, rt)
        return aa, rt, v, D, delta

    for step in range(300):
        opt.zero_grad()
        aa, rt, v, D, delta = pose()
        # Preserve the recorded stride, but do not protect pre-existing foot crossing.
        loss = 50*((v-old)/rig.diag).square().mean()+.1*delta.square().mean()
        lengths = torch.linalg.vector_norm(v[:, edges[:, 0]]-v[:, edges[:, 1]], dim=-1)
        strain = torch.relu(torch.abs(lengths/length-1)-.25).square()
        loss += 6*strain.topk(min(100, len(edges)), dim=1).values.mean()
        floor_error = torch.relu(floor+.00015*rig.diag-v[:, :, 2].min(1).values)/rig.diag
        loss += 20000*floor_error.square().mean()
        for j, (ids, weight, target) in enumerate(zip(soles, weights, targets)):
            foot = v[:, ids]; center = foot.mean(1)
            loss += 2500*(((center-target)/rig.diag).square().sum(1)*weight).mean()
            rest_sole = torch.tensor(rig.verts_world[ids]-rig.verts_world[ids].mean(0))
            loss += 2500*((foot-center[:, None]-rest_sole)/rig.diag).square().mean((1, 2)).mul(weight).mean()
            # Keep swing feet on their side, with limited lateral excursion.
            loss += 100*((center[:, 0]-target[:, 0])/rig.diag).square().mean()
        loss += 8*(torch.roll(delta, -1, 0)-2*delta+torch.roll(delta, 1, 0)).square().mean()
        loss += 80*((torch.roll(rt, -1, 0)-2*rt+torch.roll(rt, 1, 0))/rig.diag).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite contact solve')
        loss.backward(); opt.step(); schedule.step()
        if step%100 == 0 or step==299:
            print(step, 'loss', round(float(loss.detach()), 5), 'penetration', float(floor_error.max().detach()), flush=True)
    with torch.no_grad():
        aa, rt, v, D, delta = pose()
    R, t = fk(rig, aa.numpy(), rt.numpy())
    verts = motion_vertices(rig, R, t)
    # An explicit periodic upward envelope removes residual sampled penetration.
    needed = np.maximum(floor+.00015*rig.diag-verts[:, :, 2].min(1), 0)
    lift = np.maximum(needed, gaussian_filter1d(maximum_filter1d(needed, size=3, mode='wrap'), .7, mode='wrap'))
    t[:, :, 2] += lift[:, None]
    verts = motion_vertices(rig, R, t)
    np.savez_compressed(OUT/'solve.npz', R=R, t=t, fps=fps)
    # The final closure key is stored in the file, but never replayed as a hold.
    closedR, closedt = np.r_[R, R[:1]], np.r_[t, t[:1]]
    bvh.write(build_bvh(rig, closedR, closedt, fps), OUT/'run.bvh')
    export = export_skeletal(Settings(), SKIN/'rigged.glb', OUT/'run.bvh', OUT,
        preview=False, loop=True, bake_npz=OUT/'bake.npz', log_dir=OUT)
    quality = check_export(Settings(), SKIN/'rig_data.npz', {'glb': export['out']}, OUT/'quality',
        frames=T+1, fps=fps, playback='loop', expected=OUT/'bake.npz', first_frame=0)
    actual = vcache.load(OUT/'quality/glb_reimport.npz')['verts'][:-1]
    metrics = []
    for j, ids in enumerate(soles):
        center = actual[:, ids].mean(1)
        velocity = (np.roll(center, -1, axis=0)-center)*fps
        support = (contacts[j]>.8)&(np.roll(contacts[j], -1)>.8)
        slip = velocity[support, :2]-np.array([0, belt])
        metrics.append({'side':'LR'[j], 'inferred_stance_frames': np.flatnonzero(contacts[j]>.8).tolist(),
            'belt_compensated_slip_max_pct_diag_per_second': float(np.linalg.norm(slip, axis=1).max()/rig.diag*100),
            'sole_height_spread_max_pct_diag_in_stance':float(np.ptp(actual[:, ids, 2], axis=1)[contacts[j]>.8].max()/rig.diag*100)})
    dump(OUT/'result.json', {'status':quality['status'], 'quality':str(quality['report']), 'export':str(export['out']),
        'source_frames':[start, end], 'frames':T, 'fps':fps, 'duration_seconds':T/fps,
        'authored_periodic_fit':{'harmonics':4, 'contact_correction_harmonics':5},
        'inferred_belt_speed_model_units_per_second':belt, 'contact_metrics':metrics,
        'max_final_root_clearance_lift':float(lift.max()), 'seam':seam_report(actual, rig.diag),
        'strain_same_original_regions':strain_report(load_rig(CHAR/'rig/rig_data.npz'), actual),
        'limitations':['Authored periodic/contact correction from a saved stride, not an untouched video recovery.',
            'Stance and belt speed are inferred; verify controller speed in game.',
            'Mesh deformation gates still apply; no quality threshold was relaxed.']})
    print('Saved',OUT/'result.json',flush=True)


def smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)


if __name__=='__main__':
    main()
