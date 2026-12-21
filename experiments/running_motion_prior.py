"""Explicit, inspectable running assumptions for a motion-only experiment.

Cadence comes from the seed's foot excursions. Contact duty and swing clearance
are priors, not observations or a hand-authored joint animation.
"""
import numpy as np
from scipy.signal import find_peaks


def infer_schedule(rig, rotations, pivots, frames, fps, duty=.36):
    if not 0 < duty < .5:
        raise ValueError('Running duty must leave flight between alternate supports')
    ix = {name: i for i, name in enumerate(rig.bone_names)}
    forward = -rotations[:, ix['Hip'], :, 1].copy()
    forward[:, 2] = 0
    forward /= np.linalg.norm(forward, axis=1, keepdims=True).clip(1e-8)
    signals = np.stack([
        ((pivots[:, ix[s+'_Foot']] - pivots[:, ix['Hip']]) * forward).sum(1)
        for s in 'LR'], axis=1)
    # A leg-length-relative prominence prevents pixel or world-scale constants.
    length = sum(np.linalg.norm(rig.heads[ix['L_'+b]]-rig.heads[ix['L_'+a]])
                 for a, b in [('Thigh', 'Calf'), ('Calf', 'Foot')])
    peaks = [find_peaks(signals[:, j], prominence=length*.18,
                        distance=max(2, int(fps*.45)))[0] for j in range(2)]
    intervals = np.concatenate([np.diff(frames[p]) for p in peaks])
    if len(intervals) < 2 or any(len(p) < 2 for p in peaks):
        raise ValueError('Insufficient repeated excursions to infer running cadence')
    period = float(np.median(intervals))
    if np.std(intervals)/period > .15:
        raise ValueError('Cadence is too irregular for this periodic prior')
    origin = frames[peaks[0][0]]
    times = np.concatenate([frames[p] for p in peaks])
    cycles = np.concatenate([np.round((frames[p]-origin)/period-j*.5)+j*.5
                             for j, p in enumerate(peaks)])
    design = np.c_[cycles, np.ones(len(cycles))]
    period, peak_origin = np.linalg.lstsq(design, times, rcond=None)[0]
    # Touchdown follows maximum forward excursion; this offset is an assumption.
    touchdown = peak_origin + .08*period
    phase = ((frames[:, None]-touchdown)/period - np.array([0., .5])) % 1
    stance = phase < duty
    swing = np.clip((phase-duty)/(1-duty), 0, 1)
    clearance = length*.10*np.sin(np.pi*swing)
    # Common in-place belt speed estimated from seed stance, never a foot lock.
    velocities = np.diff(signals, axis=0)*fps
    interior = stance[:-1] & stance[1:]
    belt_speed = float(np.median(-velocities[interior]))
    if belt_speed <= 0:
        raise ValueError('Seed support motion does not travel backward')
    metadata = dict(period_frames=float(period), touchdown_origin=float(touchdown),
                    excursion_peaks={s: frames[p].tolist() for s, p in zip('LR', peaks)},
                    phase_fit_residual_frames=(times-design@np.array([period, peak_origin])).tolist(),
                    duty=duty, touchdown_offset_cycles=.08, leg_length=float(length),
                    swing_clearance_peak=float(length*.10), belt_speed=belt_speed,
                    assumptions=['Alternating equal-duration supports',
                                 'Touchdown 0.08 cycles after forward excursion peak',
                                 f'{duty:.0%} support duty and 10% leg-length swing clearance',
                                 'Shared backward belt speed for in-place running'],
                    status='inferred_prior_not_observed_contacts')
    return phase, stance, clearance, metadata
