"""Measured playback boundaries for in-place locomotion and settled one-shot endings.

Loop selection preserves the interior motion. It never crossfades feet or
silently removes root travel. Thresholds are explicit, normalized diagnostics.
"""
from __future__ import annotations

import numpy as np


def _validate(verts, fps, diag):
    v = np.asarray(verts, dtype=float)
    if v.ndim != 3 or v.shape[2] != 3 or len(v) < 4 or not np.isfinite(v).all():
        raise ValueError('Expected at least four finite frames of (frames, vertices, 3) positions')
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(diag) or diag <= 0:
        raise ValueError('fps and diagonal must be positive and finite')
    return v


def seam_report(verts, diag):
    """Metrics for a video cycle WITHOUT a duplicate final closure frame."""
    v = _validate(verts, 1, diag)
    delta = np.roll(v, -1, axis=0)-v
    rms = lambda x: float(np.sqrt(np.mean(np.sum(x*x, axis=-1)))/diag*100)
    steps = np.array([rms(x) for x in delta[:-1]])
    return {'frames': len(v), 'seam_step_pct_diag': rms(delta[-1]),
            'interior_step_p95_pct_diag': float(np.percentile(steps, 95)),
            'seam_acceleration_pct_diag_per_frame2': max(rms(delta[-1]-delta[-2]), rms(delta[0]-delta[-1])),
            'interior_acceleration_p95_pct_diag_per_frame2': float(np.percentile([rms(x) for x in np.diff(delta[:-1], axis=0)],95))}


def find_locomotion_loop(verts, fps, diag, foot_indices, *, front=(0,-1,0),
                         min_seconds=.65, max_seconds=2.5, pose_tolerance_pct=.25,
                         foot_tolerance_pct=.4, velocity_tolerance_pct=.25):
    """Find matching phase endpoints [start,end], then play [start,end) at original fps.

    Needs one neighboring frame on each side for central velocity estimates.
    Foot phase is a height/forward-velocity heuristic, not ground-truth contact.
    A non-looping or nearly static clip fails instead of being forced to loop.
    """
    v = _validate(verts, fps, diag)
    if len(foot_indices) < 2 or any(len(x) == 0 for x in foot_indices):
        raise ValueError('Locomotion validation requires at least two nonempty foot groups')
    feet = np.stack([v[:, ids].mean(1) for ids in foot_indices], axis=1)
    fv = np.gradient(feet, axis=0)
    axis = np.asarray(front, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
        raise ValueError('front must be a finite nonzero three-vector')
    axis = axis / np.linalg.norm(axis)
    low = feet[:,:,2].min(0)
    height = np.ptp(feet[:,:,2], axis=0)
    phase = np.stack([feet[:,:,2] <= low + .2*height, fv@axis <= 0], axis=-1)
    min_frames = max(4, int(np.ceil(min_seconds*fps)))
    max_frames = min(len(v)-3, int(np.floor(max_seconds*fps)))
    candidates = []
    rms = lambda x: float(np.sqrt(np.mean(np.sum(x*x,axis=-1)))/diag*100)
    for start in range(1, len(v)-min_frames-1):
        for end in range(start+min_frames, min(len(v)-1,start+max_frames+1)):
            pose = rms(v[end]-v[start])
            foot = float(np.linalg.norm(feet[end]-feet[start],axis=-1).max()/diag*100)
            velocity = float(np.linalg.norm(fv[end]-fv[start],axis=-1).max()/diag*100)
            phase_mismatch = int(np.count_nonzero(phase[start] != phase[end]))
            excursion = float(np.linalg.norm(np.ptp(feet[start:end],axis=0),axis=-1).max()/diag*100)
            passed = (pose <= pose_tolerance_pct and foot <= foot_tolerance_pct and
                      velocity <= velocity_tolerance_pct and phase_mismatch == 0 and excursion >= 2.)
            if passed:
                seam = seam_report(v[start:end], diag)
                passed = (seam['seam_step_pct_diag'] <= max(.1,1.5*seam['interior_step_p95_pct_diag']) and
                          seam['seam_acceleration_pct_diag_per_frame2'] <=
                          max(.1,1.5*seam['interior_acceleration_p95_pct_diag_per_frame2']))
            candidates.append({'start': start, 'end_exclusive': end, 'frames': end-start,
                'duration_seconds': (end-start)/fps, 'pose_gap_pct_diag': pose,
                'max_foot_gap_pct_diag': foot, 'max_foot_velocity_gap_pct_diag_per_frame': velocity,
                'foot_phase_mismatches': phase_mismatch, 'foot_excursion_pct_diag': excursion,
                'passed': bool(passed), 'score': pose + foot + velocity})
    accepted = sorted((x for x in candidates if x['passed']), key=lambda x: (x['score'], -x['frames']))
    if not accepted:
        best = min(candidates, key=lambda x:x['score']) if candidates else None
        return {'passed': False, 'reason': 'No complete moving cycle passes pose, foot-phase and velocity checks', 'best_candidate': best}
    chosen = accepted[0]
    return {**chosen, 'accepted_candidates': len(accepted),
            'thresholds': {'pose_pct_diag': pose_tolerance_pct, 'foot_pct_diag': foot_tolerance_pct,
                           'velocity_pct_diag_per_frame': velocity_tolerance_pct},
            'seam': seam_report(v[chosen['start']:chosen['end_exclusive']], diag)}


def settled_end(verts, fps, diag, *, hold_seconds=1., max_speed_pct_diag_per_second=1.):
    """Report whether the full final hold interval is quiet; does not manufacture a stop."""
    v = _validate(verts, fps, diag)
    intervals = int(np.ceil(hold_seconds*fps - 1e-5))
    if intervals < 1 or len(v) < intervals+1:
        return {'passed': False, 'reason': 'Clip is shorter than the requested settled hold'}
    speed = np.linalg.norm(np.diff(v[-intervals-1:],axis=0),axis=-1)*fps/diag*100
    # A small moving paw must not be hidden by a whole-body average or percentile.
    peak = float(speed.max())
    return {'passed': peak <= max_speed_pct_diag_per_second, 'hold_seconds': intervals/fps,
            'peak_vertex_speed_pct_diag_per_second': peak,
            'threshold_pct_diag_per_second': max_speed_pct_diag_per_second}
