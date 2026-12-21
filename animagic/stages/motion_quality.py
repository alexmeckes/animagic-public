"""Conservative final-mesh checks, independent of the motion-routing score.

Distances use the rest mesh's WORLD diagonal. Contact regions and ground are
inferred from the prepared rig, not certified anatomy or observed contacts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import vcache
from ..blender_runner import run_script
from ..rig import load_rig
from ..surface import infer_attachments, continuity_report
from .contact_cleanup import paw_groups, runs
from .playback import seam_report, settled_end


@dataclass(frozen=True)
class QualityPolicy:
    version: int = 3
    penetration_pct_diag: float = .05
    edge_strain_pct: float = 25.
    added_edge_strain_pct: float = 5.
    contact_height_pct_diag: float = .5
    contact_seconds: float = .12
    slip_pct_diag_per_second: float = 5.
    sole_spread_pct_diag: float = 1.
    stop_speed_pct_diag_per_second: float = 1.
    stop_seconds: float = 1.
    roundtrip_error_pct_diag: float = .01
    acceleration_pct_diag_per_second2: float = 2000.


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _check(values, limit, fps):
    """A maximum gate with all failing frame indices; no percentile hides one paw."""
    values = np.asarray(values)
    if not np.isfinite(values).all():
        return {'passed': False, 'peak': None, 'threshold': limit,
                'reason': 'Nonfinite measurement', 'failed_frames': np.flatnonzero(~np.isfinite(values)).tolist()}
    frames = np.flatnonzero(values > limit)
    worst = int(np.argmax(values))
    return {'passed': not len(frames), 'peak': float(values[worst]), 'threshold': limit,
            'worst_frame': worst, 'worst_seconds': worst/fps, 'failed_frames': frames.tolist()}


def evaluate_mesh(rig, cache, *, playback=None, baseline=None, policy=QualityPolicy()):
    if playback not in (None, 'loop', 'one-shot'):
        raise ValueError('playback must be loop or one-shot')
    v = vcache.to_zup(cache['verts'], cache['up']).astype(float)
    fps = float(cache['fps'])
    diag = vcache.bbox_diagonal(rig.verts_world)
    report = {'policy': asdict(policy), 'normalization': 'rest mesh world diagonal',
              'frame_indexing': 'zero-based sampled frames', 'checks': {}, 'paws': [],
              'assumptions': ['Ground is the lowest rest vertex; paw regions are inferred from skin weights.',
                              'Near-ground sustained intervals are candidate contacts, not ground-truth labels.'],
              'not_checked': ['anatomical joint limits', 'self-intersection', 'source-video fidelity',
                              'semantic correctness of the action']}
    checks = report['checks']
    valid = (v.ndim == 3 and v.shape[2] == 3 and v.shape[0] >= 4 and v.shape[1] > 0 and
             np.isfinite(v).all() and np.isfinite(fps) and fps > 0 and np.isfinite(diag) and diag > 0)
    checks['finite_motion'] = {'passed': bool(valid)}
    if not valid:
        return _finish(report)
    report.update(frames=len(v), fps=fps, world_diagonal=diag)
    floor = float(rig.verts_world[:, 2].min())
    report['floor_z'] = floor
    checks['ground_penetration'] = _check(np.maximum(0, floor-v[:, :, 2].min(1))/diag*100,
                                          policy.penetration_pct_diag, fps)
    acceleration = np.r_[0., 0., np.linalg.norm(np.diff(v, n=2, axis=0), axis=-1).max(1)*fps**2/diag*100]
    checks['abrupt_acceleration_pct_diag_per_second2'] = _check(acceleration, policy.acceleration_pct_diag_per_second2, fps)
    correspondence = v.shape[1] == len(rig.verts_world) and np.array_equal(cache['faces'], rig.faces)
    checks['rig_correspondence'] = {'passed': bool(correspondence)}
    if correspondence:
        checks['surface_continuity'] = continuity_report(
            rig.verts_world, v, infer_attachments(rig.verts_world, rig.faces, rig.objects))
        groups = paw_groups(rig)
        checks['paw_regions'] = {'passed': len(groups) >= 2, 'count': len(groups)}
        edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]],
                                                  rig.faces[:, [2, 0]]]), axis=1), axis=0)
        base = None
        if baseline is not None:
            candidate = vcache.to_zup(baseline['verts'], baseline['up'])
            compatible = candidate.shape == v.shape and np.array_equal(baseline['faces'], rig.faces) and np.isfinite(candidate).all()
            checks['baseline_correspondence'] = {'passed': bool(compatible)}
            if compatible:
                base = candidate
        for group in groups:
            ids = group['collision_idx']
            sole = group['vert_idx']
            # Use the rest sole surface, not all leg vertices selected near the floor.
            sole = sole[rig.verts_world[sole, 2] <= rig.verts_world[sole, 2].min()+.006*diag]
            paw = {'bone': rig.bone_names[group['bone']], 'checks': {}}
            pc = paw['checks']
            selected = edges[np.isin(edges, ids).all(1)]
            rest = np.linalg.norm(rig.verts_world[selected[:, 0]]-rig.verts_world[selected[:, 1]], axis=-1)
            selected, rest = selected[rest > diag*1e-6], rest[rest > diag*1e-6]
            pc['deformation_coverage'] = {'passed': bool(len(selected))}
            if len(selected):
                lengths = np.linalg.norm(v[:, selected[:, 0]]-v[:, selected[:, 1]], axis=-1)
                pc['edge_strain_pct'] = _check(np.max(np.abs(lengths/rest-1), axis=1)*100,
                                              policy.edge_strain_pct, fps)
                if base is not None:
                    old = np.linalg.norm(base[:, selected[:, 0]]-base[:, selected[:, 1]], axis=-1)
                    # Relative to rest length; robust to already-collapsed input edges.
                    pc['added_edge_strain_pct'] = _check(np.max(np.abs(lengths-old)/rest, axis=1)*100,
                                                         policy.added_edge_strain_pct, fps)
            low = v[:, sole, 2].min(1)
            contact = low <= floor + policy.contact_height_pct_diag/100*diag
            support = np.zeros(len(v), bool)
            ramp = max(1, round(policy.contact_seconds*fps))
            for start, end in runs(contact):
                if end-start >= 2*ramp+1:
                    support[start+ramp:end-ramp if end < len(v) else end] = True
            paw['support_frames'] = np.flatnonzero(support).tolist()
            centers = v[:, sole].mean(1)
            speed = np.r_[0., np.linalg.norm(np.diff(centers[:, :2], axis=0), axis=1)*fps/diag*100]
            speed[~(support & np.r_[False, support[:-1]])] = 0
            pc['contact_slip_pct_diag_per_second'] = _check(speed, policy.slip_pct_diag_per_second, fps)
            spread = np.ptp(v[:, sole, 2], axis=1)/diag*100
            spread[~support] = 0
            pc['sole_spread_pct_diag'] = _check(spread, policy.sole_spread_pct_diag, fps)
            report['paws'].append(paw)
    if playback == 'one-shot':
        checks['playback'] = settled_end(v, fps, diag, hold_seconds=policy.stop_seconds,
                                         max_speed_pct_diag_per_second=policy.stop_speed_pct_diag_per_second)
    elif playback == 'loop':
        # Validate the delivered interval, never search for a better subclip here.
        duplicate = np.linalg.norm(v[-1]-v[0], axis=1).max()/diag < 1e-5
        cycle = v[:-1] if duplicate and len(v) > 4 else v
        seam = seam_report(cycle, diag)
        checks['playback'] = {'passed': bool(
            seam['seam_step_pct_diag'] <= max(.1, 1.5*seam['interior_step_p95_pct_diag']) and
            seam['seam_acceleration_pct_diag_per_frame2'] <= max(.1, 1.5*seam['interior_acceleration_p95_pct_diag_per_frame2'])),
            'duplicate_closure_frame': bool(duplicate), **seam}
    else:
        checks['playback'] = {'passed': False, 'reason': 'Playback intent is unspecified; choose loop or one-shot.'}
    report['playback_requested'] = playback
    return _finish(report)


def _finish(report):
    failures = [name for name, check in report['checks'].items() if not check['passed']]
    for paw in report['paws']:
        failures += [f"{paw['bone']}/{name}" for name, check in paw['checks'].items() if not check['passed']]
    report.update(status='needs_review' if failures else 'passed', failed_checks=failures)
    return report


def roundtrip_errors(cache, expected):
    """Compare vertex identity or ordered triangle corners, without nearest matching.

    glTF may split a vertex at a normal/UV seam. Corner comparison validates
    surface roundtrip only; it does not supply rig/weight correspondence.
    """
    if expected is None or len(cache['verts']) != len(expected['verts']):
        return None, 'Missing or incompatible pre-export bake.'
    a = vcache.to_zup(cache['verts'], cache['up'])
    b = vcache.to_zup(expected['verts'], expected['up'])
    af, bf = cache['faces'], expected['faces']
    if a.shape == b.shape and np.array_equal(af, bf):
        return np.linalg.norm(a-b, axis=-1).max(1), 'vertex_index'
    if (af.shape != bf.shape or not len(af) or
            len(np.unique(af)) != a.shape[1] or len(np.unique(bf)) != b.shape[1]):
        return None, 'No complete ordered-corner comparison; topology/correspondence needs review.'
    error = np.linalg.norm(a[:, af]-b[:, bf], axis=-1).reshape(len(a), -1).max(1)
    return error, 'ordered_triangle_corners; rig correspondence remains separately checked'


def check_export(settings, rig_path, files, out_dir, *, frames, fps, playback=None, expected=None, baseline=None, first_frame=1,
                 measurement_profile=None):
    """Always inspect the selected export, even when earlier pipeline stages are cached.

    No repair or generation is launched. Failed candidates remain available for
    review, but do not enter the approved_export list. Unknowns fail closed.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    policy = QualityPolicy()
    result = {'status': 'needs_review', 'artifacts': {}, 'approved_export': {},
              'policy': asdict(policy), 'rig_sha256': sha256(rig_path),
              'repair': {'attempts': 0, 'reason': 'No automatic repair is validated across the frozen regression suite.'}}
    rig = load_rig(rig_path)
    expected_cache = vcache.load(expected) if expected and Path(expected).exists() else None
    baseline_cache = None
    if baseline and Path(baseline).exists():
        baseline_cache = load_baseline(rig, baseline)
        result['baseline_sha256'] = sha256(baseline)
    else:
        result['baseline_comparison'] = 'unavailable; absolute deformation checks still apply'
    result['implementation_sha256'] = sha256(__file__)
    result['surface_implementation_sha256'] = sha256(Path(__file__).parents[1]/'surface.py')
    result['report'] = str(out/'report.json')
    (out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    for kind in ('glb', 'abc'):
        if not files.get(kind):
            continue
        path = Path(files[kind])
        try:
            fingerprint = sha256(path)
            bake = out/f'{kind}_reimport.npz'
            # Preserve fractional source timing. Set it BEFORE importing so
            # Blender converts glTF seconds to the correct frame numbers.
            export_fps = float(fps)
            meta = run_script(settings, 'bake_vertices', input=str(path), out=str(bake),
                              start=first_frame, end=first_frame+int(frames)-1, fps=export_fps, log_path=out/f'{kind}_reimport.log')
            cache = vcache.load(bake)
            report = evaluate_mesh(rig, cache, playback=playback, baseline=baseline_cache, policy=policy)
            report.update(path=str(path), sha256=fingerprint, bake=str(bake), import_metadata=meta)
            error, correspondence = roundtrip_errors(cache, expected_cache)
            if error is not None:
                report['checks']['export_roundtrip'] = _check(error/report['world_diagonal']*100,
                                                             policy.roundtrip_error_pct_diag, export_fps)
                report['checks']['export_roundtrip']['comparison'] = correspondence
                report['expected_sha256'] = sha256(expected)
            else:
                report['checks']['export_roundtrip'] = {'passed': False, 'reason': correspondence}
            # Prevent certifying a clamped/static import that lost its action.
            report['checks']['animation_present'] = {'passed': bool(meta.get('has_animation'))}
            from ..measurements import check_measurements, load_profile
            dense_bake = out/f'{kind}_subframes.npz'
            # Bad or missing evidence still produces explicit failed checks below.
            # Only validated profiles can set sampling cost or select semantic faces.
            try:
                mp, _ = load_profile(measurement_profile, rig_path, rig, int(frames), export_fps,
                                     files.get('source_video'))
                run_script(settings, 'bake_vertices', input=str(path), out=str(dense_bake),
                           start=first_frame, end=first_frame+int(frames)-1, fps=export_fps,
                           substeps=mp.substeps, log_path=out/f'{kind}_subframes.log')
                dense_cache = vcache.load(dense_bake)
                dense_keys = dict(dense_cache, verts=dense_cache['verts'][::mp.substeps])
                dense_error, _ = roundtrip_errors(dense_keys, cache)
                dense_matches = dense_error is not None and bool(np.all(dense_error <= 1e-6))
            except Exception:
                dense_matches = False
            measured = check_measurements(settings, rig_path, rig, dense_bake, measurement_profile,
                out/f'{kind}_measurements', frames=int(frames), fps=export_fps,
                source_video=files.get('source_video'), correspondence=bool(dense_matches and error is not None and
                    report['checks']['export_roundtrip']['passed'] and expected_cache is not None and
                    np.array_equal(expected_cache['faces'], rig.faces) and
                    expected_cache['verts'].shape[1] == len(rig.verts_world)))
            report['checks'].update(measured['checks'])
            report['measurements'] = measured
            report['not_checked'].extend(measured['not_checked'])
            if 'report' in measured['checks']['surface_intersections']:
                report['not_checked'].remove('self-intersection')
            if measured['checks']['source_surface_visibility'].get('coverage'):
                report['not_checked'].remove('source-video fidelity')
                report['not_checked'].append('source-video fidelity beyond checked visible surface centroids')
            if kind == 'glb' and playback == 'loop':
                key_range = meta.get('key_frame_range')
                report['checks']['loop_time_origin'] = {
                    'passed': bool(key_range is not None and abs(key_range[0]) < 1e-4 and first_frame == 0),
                    'reason': 'Loop GLB must start at time zero; a leading hold is not a validated cycle.',
                    'key_frame_range': key_range}
            _finish(report)
        except Exception as exc:
            report = {'status': 'needs_review', 'path': str(path), 'error': f'{type(exc).__name__}: {exc}',
                      'failed_checks': ['export_inspection']}
        result['artifacts'][kind] = report
    if result['artifacts'] and all(r['status'] == 'passed' for r in result['artifacts'].values()):
        result['status'] = 'passed'
        result['approved_export'] = {k: files[k] for k in result['artifacts']}
    result['report'] = str(out/'report.json')
    result['next_action'] = ('Review failed paw/frame checks, verify the inferred floor and paw regions, then repair the responsible stage and rerun check-motion.'
                             if result['status'] == 'needs_review' else 'Automated mesh checks passed; assess action fidelity and visual quality before release.')
    (out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def load_baseline(rig, path):
    """Evaluate a saved pre-cleanup solve without another fit or Blender export."""
    if Path(path).suffix != '.bvh':
        return vcache.load(path)
    from .. import bvh
    from .cleanup import motion_vertices
    motion = bvh.load(path)
    positions, rotations = bvh.forward_kinematics(motion)
    indices = [motion.index(name) for name in rig.bone_names]
    if None in indices:
        raise ValueError('Baseline BVH does not contain every rig bone')
    verts = motion_vertices(rig, rotations[:, indices], positions[:, indices]-rig.heads)
    return {'verts': verts, 'faces': rig.faces, 'fps': motion.fps, 'up': 'z'}
