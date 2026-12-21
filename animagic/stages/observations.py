"""Read-only tracking evidence inventory; not a pose-confidence or approval gate."""
from pathlib import Path
import hashlib
import json

import numpy as np


def _gaps(seen, fps):
    edges = np.diff(np.r_[False, ~seen, False].astype(int))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [{'first_frame': int(a), 'last_frame': int(b-1),
             'sample_duration_seconds': float((b-a)/fps)} for a, b in zip(starts, stops)]


def evaluate_observations(rig, data):
    """Count visible, non-rejected finite samples on dominant-weight regions.

    Subtree regions include descendants without assuming anatomical bone names.
    They deliberately do not claim that one observed vertex constrains a joint.
    """
    required = {'tracks', 'visibility', 'vert_idx', 'fps'}
    if missing := required.difference(data):
        raise ValueError('Tracking cache lacks required fields: ' + ', '.join(sorted(missing)))
    xy, vis, ids = (np.asarray(data[k]) for k in ('tracks', 'visibility', 'vert_idx'))
    fps = float(data['fps'])
    if (xy.ndim != 3 or xy.shape[2] != 2 or vis.shape != xy.shape[:2]
            or ids.shape != (xy.shape[1],) or not len(xy)
            or not np.isfinite(fps) or fps <= 0):
        raise ValueError('Invalid tracking dimensions or FPS')
    if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= len(rig.weights)):
        raise ValueError('Track vertex indices do not belong to this rig')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Duplicate vertex queries must be merged before reporting evidence')
    mask_known = 'observation_mask' in data
    mask = np.asarray(data.get('observation_mask', np.ones_like(vis, dtype=bool)))
    if mask.shape != vis.shape or mask.dtype != np.bool_:
        raise ValueError('Observation mask must be boolean and match visibility')
    if (rig.weights.shape != (len(rig.verts_world), rig.n_bones)
            or not np.isfinite(rig.weights).all() or np.any(rig.weights < 0)
            or not np.allclose(rig.weights.sum(1), 1, atol=1e-5)
            or any(not (-1 <= p < b) for b, p in enumerate(rig.parents))):
        raise ValueError('Invalid rig weights or hierarchy')
    finite = np.isfinite(xy).all(2) & np.isfinite(vis)
    accepted = finite & (vis >= .5) & mask
    part = rig.weights.argmax(1)

    def region(bones):
        vertices = np.flatnonzero(np.isin(part, bones))
        cols = np.flatnonzero(np.isin(part[ids], bones))
        counts = accepted[:, cols].sum(1)
        seen = counts > 0
        gaps = _gaps(seen, fps)
        return {'mesh_vertices': int(len(vertices)), 'queried_vertices': int(len(cols)),
                'accepted_frame_points': int(counts.sum()),
                'frames_with_evidence': int(seen.sum()),
                'frame_coverage_fraction': float(seen.mean()),
                'accepted_points_per_frame': counts.tolist(),
                'longest_gap_seconds': max((g['sample_duration_seconds'] for g in gaps), default=0.),
                'gaps': gaps,
                'evidence': ('no_dominant_vertices' if not len(vertices) else
                             'none' if not seen.any() else 'partial' if not seen.all() else 'every_frame')}

    bones = []
    for b, name in enumerate(rig.bone_names):
        descendants = {b}
        for child, parent in enumerate(rig.parents):
            if parent in descendants:
                descendants.add(child)
        bones.append({'name': name, 'index': b, 'direct': region([b]),
                      'subtree': region(sorted(descendants))})
    return {'version': 1, 'purpose': 'diagnostic_only', 'frames': len(xy), 'fps': fps,
            'mask_provenance': str(data.get('mask_provenance', 'stored' if mask_known else 'unknown')),
            'evidence_definition': 'Finite points with visibility >= 0.5 and no recorded rejection',
            'invalid_frame_points': int((~finite).sum()),
            'explicitly_rejected_frame_points': int((~mask).sum()) if mask_known else None,
            'bones': bones,
            'unobserved_subtrees': [b['name'] for b in bones if b['subtree']['evidence'] == 'none'],
            'limitations': ['Dominant-weight regions are inferred, not anatomical labels.',
                            'Visible samples do not establish correct identity, depth, or sufficient pose constraints.',
                            'Unknown rejection provenance cannot distinguish occlusion from filtering.',
                            'Backward-tracked observations before their seed frame are included.',
                            'No solver weights, animation, approval, or provider behavior are changed.']}


def inspect_observations(rig_path, tracks_path, output):
    from ..rig import load_rig
    from .track import load_tracks
    rig_path, tracks_path, output = map(Path, (rig_path, tracks_path, output))
    data = load_tracks(tracks_path)
    report = evaluate_observations(load_rig(rig_path), data)
    report['inputs'] = {label: {'path': str(path.resolve()),
                              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                        for label, path in [('rig', rig_path), ('tracks', tracks_path)]}
    # Hash the effective mask too: legacy recovery depends on raw round files.
    effective = data.get('observation_mask')
    report['effective_mask_sha256'] = (hashlib.sha256(np.asarray(effective, dtype=bool).tobytes()).hexdigest()
                                       if effective is not None else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return {'report': str(output), 'unobserved_subtrees': report['unobserved_subtrees'],
            'mask_provenance': report['mask_provenance'], 'purpose': 'diagnostic_only'}


def observation_uncertainties(reports, profile=None):
    """Missing evidence is an unresolved review requirement, never recovered truth."""
    profile = json.loads(Path(profile).read_text()) if profile and not isinstance(profile, dict) else profile
    required = set((profile or {}).get('required_regions', []))
    problems = []
    if not reports:
        return [{'kind': 'observations_unchecked', 'resolution': 'Source/motion review required'}]
    for clip, report in enumerate(reports):
        for bone in report['bones']:
            if required and bone['name'] not in required: continue
            region = bone['direct'] if required else bone['subtree']
            if region['evidence'] == 'no_dominant_vertices':
                if required: problems.append({'clip': clip, 'region': bone['name'], 'kind': 'no_region_correspondence'})
                continue
            if region['frame_coverage_fraction'] < 1:
                problems.append({'clip': clip, 'region': bone['name'], 'kind': 'missing_evidence',
                    'coverage': region['frame_coverage_fraction'], 'longest_gap_seconds': region['longest_gap_seconds'],
                    'resolution': 'Unresolved depth/motion. A profile supplies anatomical assumptions, not observations or a validated hidden-limb motion prior.'})
        if report.get('mask_provenance') == 'unknown':
            problems.append({'clip': clip, 'kind': 'unknown_rejection_provenance'})
    return problems
