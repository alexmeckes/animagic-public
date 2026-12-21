"""Reversible anatomical skin repair; keeps mesh, UVs, textures and skeleton."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from experiments.refit_salvage_balance import CHAR, OUT as MOTION, dump

OUT = Path('experiments/out/salvage_run_pilot/skin_repair')


def smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def repair(rig):
    w = rig.weights.copy()
    x, y, z = rig.verts_world.T
    names = rig.bone_names
    index = {n: i for i, n in enumerate(names)}
    # Auxiliary twist channels were independently solved. Their weights should
    # follow the anatomical segment rather than independent bend-like motion.
    remap = {}
    for side in 'LR':
        for segment in ['Thigh', 'Calf', 'Upperarm']:
            for number in ['01', '02']:
                remap[side+'_'+segment+'Twist'+number] = side+'_'+segment
        remap[side+'_ToeBase'] = side+'_Foot'
        for name in ['Forearm', 'ForearmTwist01', 'ForearmTwist02']:
            remap[side+'_'+name] = side+'_ForearmRepair'
        remap[side+'_Hand'] = side+'_HandRepair'
    for source, target in remap.items():
        w[:, index[target]] += w[:, index[source]]
        w[:, index[source]] = 0
    for side in 'LR':
        u, e = index[side+'_Upperarm'], index[side+'_ForearmRepair']
        mass = w[:, u]+w[:, e]
        blend = smoothstep(.215, .39, np.abs(x))
        w[:, u], w[:, e] = mass*(1-blend), mass*blend
    # Route the low-poly crotch through Waist instead of mixing opposite thighs.
    legcols = [index[s+'_'+n] for s in 'LR' for n in ['Thigh', 'Calf', 'Foot']]
    mass = w[:, legcols].sum(1)
    common = (1-smoothstep(.025, .11, np.abs(x)))*smoothstep(.11, .17, z)
    w[:, legcols] = 0
    w[:, index['Waist']] += mass*common
    # Boot and leg transitions are spatially broad; each side has its own chain.
    calf = 1-smoothstep(.13, .24, z)
    boot = 1-smoothstep(.085, .155, z)
    for side, mask in [('L', x>=0), ('R', x<0)]:
        own = mass*(1-common)*mask
        w[:, index[side+'_Thigh']] = own*(1-calf)
        w[:, index[side+'_Calf']] = own*calf*(1-boot)
        w[:, index[side+'_Foot']] = own*boot
    # Weld coincident seam copies; diffuse along mesh edges, never across air.
    _, inv = np.unique(np.round(rig.verts_world/(rig.diag*1e-7)).astype(np.int64), axis=0, return_inverse=True)
    n = inv.max()+1
    counts = np.bincount(inv)
    init = np.zeros((n, rig.n_bones)); np.add.at(init, inv, w); init /= counts[:, None]
    points = np.zeros((n, 3)); np.add.at(points, inv, rig.verts_world); points /= counts[:, None]
    edges = np.unique(np.sort(inv[np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]])], axis=1), axis=0)
    edges = edges[edges[:, 0]!=edges[:, 1]]
    length = np.linalg.norm(points[edges[:, 0]]-points[edges[:, 1]], axis=-1)
    val = 1/np.maximum(length, rig.diag*1e-5)
    adj = sparse.csr_matrix((np.r_[val, val], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n))
    avg = sparse.diags(1/np.maximum(np.asarray(adj.sum(1)).ravel(), 1e-12))@adj
    smoothed = init.copy()
    for _ in range(12):
        smoothed = .3*init+.7*(avg@smoothed)
    affected = (mass>.001) | (w[:, [index[s+'_'+n] for s in 'LR' for n in ['Upperarm', 'ForearmRepair']]].sum(1)>.001)
    w[affected] = smoothed[inv][affected]
    # Reassert the common crotch anchor after diffusion. Otherwise four-weight
    # truncation can select different calf influences across a tiny center edge.
    transfer = w[:, legcols].sum(1)*common
    w[:, legcols] *= (1-common[:, None])
    w[:, index['Waist']] += transfer
    # Coincident copies must share the final table, including sparse truncation.
    welded = np.zeros_like(init); np.add.at(welded, inv, w); welded /= counts[:, None]
    top = np.argsort(-welded, axis=1)[:, :4]
    limited = np.zeros_like(welded)
    np.put_along_axis(limited, top, np.take_along_axis(welded, top, axis=1), axis=1)
    limited[limited<1e-4] = 0
    limited /= limited.sum(1, keepdims=True)
    return limited[inv], {'helper_remap': remap, 'changed_vertices': int(np.any(np.abs(limited[inv]-rig.weights)>1e-6, axis=1).sum()),
                         'scope': 'Elbow transitions, primary leg segments, crotch and boots; same rest mesh and skeleton.'}


def strain_report(rig, vertices):
    edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]]), axis=1), axis=0)
    report = {}
    for side in 'LR':
        for part in ['Upperarm', 'Thigh']:
            bones = {rig.bone_names.index(side+'_'+part)}
            for b, p in enumerate(rig.parents):
                if p in bones:
                    bones.add(b)
            ids = np.flatnonzero(np.isin(rig.weights.argmax(1), list(bones)))
            e = edges[np.isin(edges, ids).all(1)]
            length = np.linalg.norm(rig.verts_world[e[:, 0]]-rig.verts_world[e[:, 1]], axis=1)
            keep = length>rig.diag*1e-6; e, length = e[keep], length[keep]
            strain = np.abs(np.linalg.norm(vertices[:, e[:, 0]]-vertices[:, e[:, 1]], axis=-1)/length-1)*100
            report[side+'_'+part] = {'peak_pct': float(strain.max()), 'max_frame_p95_pct': float(np.percentile(strain, 95, axis=1).max())}
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rig = load_rig(CHAR/'rig/rig_data.npz')
    weights, info = repair(rig)
    with np.load(CHAR/'rig/rig_data.npz') as z:
        data = dict(z)
    np.savez_compressed(OUT/'weights.npz', **{**data, 'weights': weights.astype(np.float32)})
    motion = np.load(MOTION/'solve.npz')
    old = motion_vertices(rig, motion['R'], motion['t'])
    new = motion_vertices(replace(rig, weights=weights), motion['R'], motion['t'])
    report = {'repair': info, 'before': strain_report(rig, old), 'after': strain_report(rig, new)}
    dump(OUT/'weights_report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
