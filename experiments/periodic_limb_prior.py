"""Experimental same-take periodic gap completion; no reference motion input."""
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation


def design(times, period):
    phase = 2*np.pi*np.asarray(times)/period
    return np.column_stack([np.ones(len(phase)), *[f(k*phase) for k in (1, 2) for f in (np.sin, np.cos)]])


def complete_gap(local, bones, donor_bones, accepted_counts, missing, fps):
    """Return local rotations and explicit abstention reasons.

    Learn cadence from other moving limbs, then fit the target's own visible
    rotations at that cadence. Ground truth, hidden pixels and full-track solves
    are deliberately absent from the interface. Bounds are fixed for this trial.
    """
    original = np.asarray(local, float)
    result = original.copy()
    missing = np.asarray(missing, bool)
    counts = np.asarray(accepted_counts)
    T = len(original); times = np.arange(T)/fps
    report = {'applied': False, 'method': 'same_take_two_harmonic_local_rotation',
              'changed_bones': list(map(int, bones))}
    def abstain(reason):
        return result, {**report, 'reason': reason}
    if original.ndim != 3 or original.shape[2] != 3 or counts.shape != (T,) or missing.shape != (T,):
        raise ValueError('Invalid pose, observation-count or missing-frame dimensions')
    if not np.isfinite(original).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Poses and FPS must be finite; FPS must be positive')
    if not missing.any(): return abstain('No withheld interval')
    # Keep samples near the missing interval out of the training set: the
    # baseline smoothness term can contaminate rotations immediately adjacent.
    train = (counts >= 3) & ~binary_dilation(missing, iterations=3)
    report['training_frames'] = np.flatnonzero(train).tolist()
    if train.sum() < 12: return abstain('Insufficient observed target motion')
    if not donor_bones: return abstain('No observed cadence donor')
    if np.linalg.norm(original[:, bones], axis=-1).max() >= np.deg2rad(170):
        return abstain('Axis-angle branch proximity; harmonic fit unsupported')
    donor = original[:, donor_bones].reshape(T, -1)
    donor -= donor.mean(0)
    energy = float(np.square(donor).sum())
    if energy/T < np.deg2rad(3)**2: return abstain('Cadence donor is nearly static')
    candidates = []
    for period in np.arange(.5, min(2., (T-1)/fps/2)+1e-8, 1/(fps*8)):
        X = design(times, period)
        fit = X@np.linalg.lstsq(X, donor, rcond=None)[0]
        candidates.append((float(np.square(fit-donor).sum()/energy), float(period)))
    if not candidates: return abstain('Clip too short for two cycles')
    error, period = min(candidates)
    report.update(period_seconds=period, donor_explained_variance=1-error)
    if error > .35: return abstain('Visible donor is not sufficiently periodic')
    bins = np.floor((times[train]/period % 1)*8).astype(int)
    report['observed_phase_bins'] = int(len(np.unique(bins)))
    if len(np.unique(bins)) < 6: return abstain('Insufficient target phase coverage')
    X = design(times, period); Y = original[:, bones].reshape(T, -1)
    coeff = np.linalg.lstsq(X[train], Y[train], rcond=None)[0]
    predicted = (X@coeff).reshape(T, len(bones), 3)
    target_energy = float(np.square(Y[train]-Y[train].mean(0)).sum())
    residual = float(np.square(X[train]@coeff-Y[train]).sum()/max(target_energy, 1e-12))
    report['target_fit_explained_variance'] = 1-residual
    if target_energy/train.sum() < np.deg2rad(3)**2 or residual > .35:
        return abstain('Observed target motion does not support this cadence')
    if np.max(np.abs(predicted)) > max(.1, np.max(np.abs(original[train][:, bones]))*1.25):
        return abstain('Prediction exceeds observed rotation envelope')
    # Three-frame easing inside each missing boundary; observed frames remain
    # exactly unchanged. Interpolate on SO(3), not directly between rotvecs.
    blend = missing.astype(float)
    for i in np.flatnonzero(missing):
        distance = min([abs(i-j) for j in np.flatnonzero(~missing)] or [4])
        u = min(1., distance/4); blend[i] = u*u*(3-2*u)
    old = Rotation.from_rotvec(original[:, bones].reshape(-1, 3))
    new = Rotation.from_rotvec(predicted.reshape(-1, 3))
    delta = (old.inv()*new).as_rotvec()*np.repeat(blend, len(bones))[:, None]
    replacement = (old*Rotation.from_rotvec(delta)).as_rotvec().reshape(T, len(bones), 3)
    result[np.ix_(missing, bones)] = replacement[missing]
    return result, {**report, 'applied': True, 'reason': 'Periodic gap candidate; requires ground-truth evaluation'}
