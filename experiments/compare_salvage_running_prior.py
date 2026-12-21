"""Compare saved poses against the same explicit running schedule.

These are diagnostics of a proposed prior, not an acceptance test for an asset.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from animagic.rig import load_rig
from animagic.stages.motion_quality import sha256


def spans(mask, frames, fps):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [dict(start_frame=int(frames[a]), end_frame_inclusive=int(frames[b-1]),
                 duration_seconds=(b-a)/fps)
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def measure(rig, path, schedule, prior):
    data = np.load(path); frames = data['source_frames']; fps = float(data['fps'])
    assert np.array_equal(frames, schedule['source_frames'])
    R = data['R']; P = data['t'] + rig.heads
    ix = {n: i for i, n in enumerate(rig.bone_names)}
    forward = -R[:, ix['Hip'], :, 1].copy(); forward[:, 2] = 0
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    weights = np.zeros_like(rig.weights)
    for b, name in enumerate(rig.bone_names):
        target = name
        for part in ['Thigh', 'Calf', 'Upperarm']:
            if part+'Twist' in name: target = name[:2]+part
        if 'ToeBase' in name: target = name[:2]+'Foot'
        if 'NeckTwist' in name: target = 'Head'
        weights[:, ix[target]] += rig.weights[:, b]
    lows = []; feet = {}; opposition = []
    for j, s in enumerate('LR'):
        b = ix[s+'_Foot']; owner = weights.argmax(1)
        rest = rig.verts_arm[owner == b]-rig.heads[b]
        vertices = rig.arm_to_world(np.einsum('tij,vj->tvi', R[:, b], rest)+P[:, b, None])
        low_id = vertices[:, :, 2].argmin(1)
        low = vertices[np.arange(len(frames)), low_id, 2]; lows.append(low)
        stance = schedule['stance'][:, j]
        # Velocity of the same lowest material point across each frame pair.
        # This accounts for boot rotation; ankle velocity alone misses rocking.
        velocity = (vertices[np.arange(1, len(frames)), low_id[:-1]]-
                    vertices[np.arange(len(frames)-1), low_id[:-1]])*fps
        interior = stance[:-1] & stance[1:]
        residual = velocity[:, :2] + prior['belt_speed']*forward[:-1, :2]
        residual = np.linalg.norm(residual[interior], axis=1)
        feet[s] = dict(support_clearance_abs_p95=float(np.percentile(abs(low[stance]), 95)),
                       support_clearance_abs_max=float(abs(low[stance]).max()),
                       support_belt_residual_median=float(np.median(residual)),
                       support_belt_residual_p95=float(np.percentile(residual, 95)),
                       support_belt_residual_p95_fraction_of_speed=float(np.percentile(residual, 95)/prior['belt_speed']))
        leg = P[:, ix[s+'_Calf']]-P[:, ix[s+'_Thigh']]
        arm = P[:, ix[s+'_ForearmRepair']]-P[:, ix[s+'_Upperarm']]
        leg_angle = np.arctan2(-(leg*forward).sum(1), -leg[:, 2])
        arm_angle = np.arctan2(-(arm*forward).sum(1), -arm[:, 2])
        opposition.append(float(np.corrcoef(leg_angle, arm_angle)[0, 1]))
    lowest = np.min(lows, axis=0); flight = lowest > .005
    requested_flight = ~schedule['stance'].any(1)
    joints = P[:, [ix[s+'_'+p] for s in 'LR' for p in ['Calf', 'Foot', 'ForearmRepair', 'HandRepair']]]
    acceleration = np.linalg.norm(np.diff(joints, n=2, axis=0)*fps**2, axis=-1)
    jerk = np.linalg.norm(np.diff(joints, n=3, axis=0)*fps**3, axis=-1)
    return dict(motion_sha256=sha256(path), feet=feet, flight_frames=int(flight.sum()),
                flight_spans=spans(flight, frames, fps),
                requested_flight_frames=int(requested_flight.sum()),
                requested_flight_frames_above_5mm=int((flight & requested_flight).sum()),
                minimum_both_feet_clearance_max=float(lowest.max()),
                arm_thigh_angle_correlation=opposition,
                joint_acceleration_p95=float(np.percentile(acceleration, 95)),
                joint_jerk_p95=float(np.percentile(jerk, 95)))


def main(out, baseline):
    rig = load_rig('runs/salvage-pear/rig/rig_data.npz')
    schedule = np.load(out/'running_schedule.npz')
    prior = json.loads((out/'running_prior.json').read_text())
    report = dict(status='motion_review_required',
                  scope='Same prior schedule for both candidates. Model-space units; no physical scale calibration. '
                        'Belt residual is a diagnostic under an assumed in-place speed, not measured ground contact. '
                        'No self-collision, mesh deformation, loop or dynamics qualification.',
                  baseline=measure(rig, baseline, schedule, prior),
                  candidate=measure(rig, out/'motion.npz', schedule, prior))
    (out/'running_comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out', type=Path); p.add_argument('baseline', type=Path)
    args = p.parse_args(); main(args.out, args.baseline)
