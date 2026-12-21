"""Provider-independent, deterministic rig qualification before paid motion work.

These are synthetic deformation probes, not certified anatomical motion ranges.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .. import bvh
from ..blender_runner import run_script
from ..rig import load_rig
from ..surface import infer_attachments, continuity_report
from .cleanup import motion_vertices
from .contact_cleanup import fk, paw_groups
from .fit import build_bvh
from .motion_quality import sha256


@dataclass(frozen=True)
class RigPolicy:
    version: int = 2
    distal_cross_limb_weight_pct: float = 5.
    distal_edge_strain_pct: float = 25.
    rest_error_pct_diag: float = .001
    probe_degrees: float = 25.


def limb_groups(rig):
    """Include terminal descendants omitted by sole detection (e.g. toe bones)."""
    groups = []
    for raw in paw_groups(rig):
        roots = [b for b in raw['bones'] if rig.parents[b] not in raw['bones']]
        if len(roots) != 1:
            continue
        bones = {roots[0]}
        for b, parent in enumerate(rig.parents):
            if parent in bones:
                bones.add(b)
        ids = np.flatnonzero(np.isin(rig.weights.argmax(1), list(bones)))
        if not len(ids):
            continue
        z = rig.verts_world[ids, 2]
        # Bottom quarter of each limb region; excludes shoulder/hip interfaces.
        distal = ids[z <= z.min()+.25*np.ptp(z)+1e-10]
        groups.append(dict(root=roots[0], bones=sorted(bones), ids=ids, distal=distal))
    return groups


def evaluate_rig(rig, front, policy=RigPolicy(), profile=None):
    report = {'policy': asdict(policy), 'checks': {}, 'limbs': [], 'poses': [],
              'limitations': ['Limb regions and pose axes are inferred, not certified anatomy.',
                             'No self-intersection, topology repair, or full joint-range certification.',
                             'A pass covers these probes only; review the pose sheet before production use.']}
    checks = report['checks']
    arrays = [rig.verts_world, rig.verts_arm, rig.weights, rig.heads, rig.tails, rig.arm_world]
    finite = all(np.isfinite(x).all() for x in arrays)
    shape = (len(rig.verts_world) > 0 and rig.weights.shape == (len(rig.verts_world), rig.n_bones)
             and rig.heads.shape == (rig.n_bones, 3) and rig.parents.shape == (rig.n_bones,))
    checks['finite_structure'] = {'passed': bool(finite and shape)}
    if not checks['finite_structure']['passed']:
        return finish(report), None
    diag = float(np.linalg.norm(np.ptp(rig.verts_world, axis=0)))
    hierarchy = rig.n_bones > 0 and np.count_nonzero(rig.parents == -1) == 1 and all(-1 <= p < b for b, p in enumerate(rig.parents))
    checks['hierarchy'] = {'passed': bool(hierarchy)}
    checks['scale'] = {'passed': bool(diag > 0 and abs(np.linalg.det(rig.arm_world[:3, :3])) > 1e-12)}
    sums = rig.weights.sum(1)
    checks['weights'] = {'passed': bool(np.all(rig.weights >= 0) and np.allclose(sums, 1, atol=1e-5)),
                         'unweighted_vertices': int((sums < 1e-6).sum()),
                         'max_influences': int((rig.weights > 0).sum(1).max())}
    checks['topology'] = {'passed': bool(rig.faces.ndim == 2 and rig.faces.shape[1] == 3 and len(rig.faces)
                                        and rig.faces.min() >= 0 and rig.faces.max() < len(rig.verts_world))}
    front = np.asarray(front, float)
    checks['facing'] = {'passed': bool(front.shape == (3,) and np.isfinite(front).all() and np.linalg.norm(front[:2]) > 1e-8)}
    if any(not c['passed'] for c in checks.values()):
        return finish(report), None
    groups = limb_groups(rig)
    checks['limb_coverage'] = {'passed': len(groups) in (2, 4), 'count': len(groups)}
    if not checks['limb_coverage']['passed']:
        return finish(report), None
    front = front.copy(); front[2] = 0; front /= np.linalg.norm(front)
    axis = np.linalg.solve(rig.arm_world[:3, :3], np.cross(front, [0, 0, 1]))
    axis /= np.linalg.norm(axis)
    local = [np.zeros((rig.n_bones, 3))]; names = ['neutral']
    for i, group in enumerate(groups):
        for name, sign in [('lift', 1), ('extend', -1), ('bend', 1)]:
            pose = np.zeros((rig.n_bones, 3))
            bone = group['bones'][min(1, len(group['bones'])-1)] if name == 'bend' else group['root']
            pose[bone] = axis*np.deg2rad(policy.probe_degrees)*sign
            local.append(pose); names.append(f'limb_{i}_{name}')
    for name, sign in [('crouch', 1), ('extension', -1)]:
        pose = np.zeros((rig.n_bones, 3))
        for group in groups:
            for i, bone in enumerate(group['bones'][:3]):
                pose[bone] = axis*np.deg2rad(policy.probe_degrees)*sign*(1 if i % 2 == 0 else -1)
        local.append(pose); names.append(name)
    if len(groups) == 4:
        pose = np.zeros((rig.n_bones, 3)); pose[0] = axis*np.deg2rad(35)
        for group in groups:
            pose[group['root']] = -axis*np.deg2rad(25)
        local.append(pose); names.append('rear_up_probe')
    if profile is not None:
        from ..character_profile import load_profile, probe_poses
        profile = load_profile(profile, rig)
        local, names = probe_poses(rig, profile)
        report['anatomical_profile'] = profile
    local = np.stack(local)
    R, t = fk(rig, local, np.zeros((len(local), 3)))
    vertices = motion_vertices(rig, R, t)
    rest_error = float(np.linalg.norm(vertices[0]-rig.verts_world, axis=1).max()/diag*100)
    checks['neutral_skinning'] = {'passed': rest_error <= policy.rest_error_pct_diag, 'peak_pct_diag': rest_error}
    attachments = infer_attachments(rig.verts_world, rig.faces, rig.objects)
    checks['surface_continuity'] = continuity_report(rig.verts_world, vertices, attachments)
    edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]]), axis=1), axis=0)
    for i, group in enumerate(groups):
        others = [b for j, g in enumerate(groups) if i != j for b in g['bones']]
        leakage = rig.weights[np.ix_(group['distal'], others)].sum(1)*100
        selected = edges[np.isin(edges, group['distal']).all(1)]
        length = np.linalg.norm(rig.verts_world[selected[:, 0]]-rig.verts_world[selected[:, 1]], axis=1)
        selected, length = selected[length > diag*1e-6], length[length > diag*1e-6]
        limb = {'root': rig.bone_names[group['root']], 'distal_vertices': len(group['distal']),
                'cross_limb_weights': {'passed': bool(leakage.max() <= policy.distal_cross_limb_weight_pct),
                                       'peak_pct': float(leakage.max()), 'threshold_pct': policy.distal_cross_limb_weight_pct,
                                       'failed_vertices': group['distal'][leakage > policy.distal_cross_limb_weight_pct].tolist()},
                'pose_deformation': {'passed': False, 'reason': 'No usable distal edges'}}
        if len(selected):
            strain = np.abs(np.linalg.norm(vertices[:, selected[:, 0]]-vertices[:, selected[:, 1]], axis=-1)/length-1)*100
            pose_index, edge_index = np.unravel_index(strain.argmax(), strain.shape)
            limb['pose_deformation'] = {'passed': bool(strain.max() <= policy.distal_edge_strain_pct),
                'peak_pct': float(strain.max()), 'threshold_pct': policy.distal_edge_strain_pct,
                'worst_pose': names[pose_index], 'worst_edge': selected[edge_index].tolist(),
                'per_pose_peak_pct': strain.max(1).tolist(), 'per_pose_p95_pct': np.percentile(strain, 95, axis=1).tolist()}
        full_edges = edges[np.isin(edges, group['ids']).all(1)]
        full_length = np.linalg.norm(rig.verts_world[full_edges[:,0]]-rig.verts_world[full_edges[:,1]],axis=1)
        valid = full_length > diag*1e-6
        full_edges, full_length = full_edges[valid], full_length[valid]
        if len(full_edges):
            full_strain = np.abs(np.linalg.norm(vertices[:,full_edges[:,0]]-vertices[:,full_edges[:,1]],axis=-1)/full_length-1)*100
            frame, edge = np.unravel_index(full_strain.argmax(),full_strain.shape)
            limb['full_limb_deformation'] = {'passed':bool(full_strain.max() <= policy.distal_edge_strain_pct),
                'peak_pct':float(full_strain.max()),'threshold_pct':policy.distal_edge_strain_pct,
                'worst_pose':names[frame],'worst_edge':full_edges[edge].tolist(),
                'per_pose_p95_pct':np.percentile(full_strain,95,axis=1).tolist(),
                'scope':'Whole inferred limb including upper-leg/body blends; same absolute limit as final motion gate.'}
        else:
            limb['full_limb_deformation'] = {'passed':False,'reason':'No usable full-limb edges'}
        report['limbs'].append(limb)
    report['poses'] = names
    report['world_diagonal'] = diag
    return finish(report), dict(verts=vertices, R=R, t=t, names=names, front=front)


def finish(report):
    failures = [k for k, v in report['checks'].items() if not v['passed']]
    for limb in report['limbs']:
        failures += [f"{limb['root']}/{k}" for k in ('cross_limb_weights', 'pose_deformation', 'full_limb_deformation')
                     if k in limb and not limb[k]['passed']]
    report.update(status='needs_review' if failures else 'passed', failed_checks=failures)
    return report


def pose_sheet(rig, probe, path):
    """Untextured, fixed-view surface renders of the actual LBS probe vertices."""
    from PIL import Image, ImageDraw
    cell_w, cell_h = 480, 240
    canvas = Image.new('RGB', (cell_w*3, cell_h*((len(probe['names'])+2)//3)), '#e6ebef')
    draw = ImageDraw.Draw(canvas)
    vertices, faces = probe['verts'], rig.faces
    center = (vertices.max(axis=(0, 1))+vertices.min(axis=(0, 1)))/2
    scale = np.linalg.norm(np.ptp(vertices.reshape(-1, 3), axis=0))
    lateral = np.cross(probe['front'], [0, 0, 1.])
    for view in range(2):
        direction = (probe['front']*.45+lateral*(1 if view == 0 else -1)+np.array([0, 0, .35]))
        direction /= np.linalg.norm(direction)
        right = np.cross([0, 0, 1.], direction); right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        for i, verts in enumerate(vertices):
            x, y = i % 3*cell_w+view*240, i//3*cell_h
            xy = np.column_stack(((verts-center)@right, -(verts-center)@up))*200/scale+[x+120, y+130]
            triangles = verts[faces]
            normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            shades = (.5+.5*np.abs(normals@np.array([.2, .4, .89])))*170+35
            for f in np.argsort(triangles.mean(1)@direction):
                c = int(np.clip(shades[f], 0, 255))
                draw.polygon([tuple(p) for p in xy[faces[f]]], fill=(c, c, min(255, c+10)))
            draw.text((x+7, y+25), 'side A' if view == 0 else 'side B', fill='#475569')
            if view == 0:
                draw.text((x+7, y+6), probe['names'][i], fill='#111827')
    canvas.save(path)


def qualify(settings, rig_path, rigged_path, out_dir, *, front, force=False, profile=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    policy = RigPolicy()
    deps = [Path(__file__), Path(__file__).with_name('contact_cleanup.py'), Path(__file__).with_name('cleanup.py'),
            Path(__file__).with_name('fit.py'), Path(__file__).with_name('ik.py'), Path(__file__).parents[1]/'rig.py',
            Path(__file__).parents[1]/'blender'/'export_rig_data.py', Path(__file__).parents[1]/'surface.py']
    from ..character_profile import load_profile
    profile = load_profile(profile, load_rig(rig_path))
    deps.append(Path(__file__).parents[1]/'character_profile.py')
    fingerprint = {'profile': profile, 'rig_data': sha256(rig_path), 'rigged_glb': sha256(rigged_path), 'policy': asdict(policy),
                   'front': np.asarray(front).tolist(), 'implementation': {p.name: sha256(p) for p in deps}}
    path = out/'report.json'
    if path.exists() and not force:
        cached = json.loads(path.read_text())
        if cached.get('fingerprint') == fingerprint and all(Path(p).exists() for p in cached.get('artifacts', {}).values()):
            return cached
    expected = load_rig(rig_path)
    inspected = out/'inspected_rig.npz'
    # Inspect the actual deliverable. A stale solver NPZ cannot qualify a changed GLB.
    run_script(settings, 'export_rig_data', input=str(rigged_path), out=str(inspected), log_path=out/'inspect_rig.log')
    rig = load_rig(inspected)
    report, probe = evaluate_rig(rig, front, policy, profile)
    same = (rig.bone_names == expected.bone_names and np.array_equal(rig.faces, expected.faces)
            and rig.weights.shape == expected.weights.shape and rig.verts_world.shape == expected.verts_world.shape
            and np.allclose(rig.weights, expected.weights, atol=1e-5, rtol=0)
            and np.allclose(rig.verts_world, expected.verts_world, atol=max(rig.diag*1e-5, 1e-8), rtol=0)
            and np.array_equal(rig.parents, expected.parents)
            and np.allclose(rig.heads, expected.heads, atol=max(rig.diag*1e-5, 1e-8), rtol=0))
    report['checks']['prepared_rig_matches_export'] = {'passed': bool(same),
        'reason': 'Compared reimported GLB geometry, skeleton and weights with prepared solver data.'}
    finish(report)
    report.update(fingerprint=fingerprint, report=str(path), artifacts={})
    if probe is not None:
        motion = out/'stress_poses.bvh'
        bvh.write(build_bvh(rig, probe['R'], probe['t'], 1), motion)
        sheet = out/'pose_sheet.png'; pose_sheet(rig, probe, sheet)
        report['artifacts'] = {'poses_bvh': str(motion), 'pose_sheet': str(sheet), 'inspected_rig': str(inspected)}
        cache = out/'stress_poses.npz'
        np.savez_compressed(cache, R=probe['R'], t=probe['t'], fps=1., bone_names=np.array(rig.bone_names), pose_names=np.array(probe['names']))
        report['artifacts']['motion'] = str(cache)
    report['next_action'] = ('Review failed limbs and repair the rig before generating motion.' if report['status'] != 'passed'
                             else 'Automatic probes passed; review pose coverage and retain the final animation gate.')
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
