# Salvage running-prior test

Measurement correction (2026-09-10): historical “torso tilt” figures below
measure only Spine02 in its own heading. They do not establish whole-body
uprightness. See the [whole-body repair](salvage-whole-body-posture.md) for
common-frame pelvis/spine/head and actual skinned-centerline measurements.

Current motion-only review candidate:
`experiments/out/salvage_run_pilot/skeleton_running_contacts`.
Status: **motion_review_required**, not an accepted animation. The Salvage source
character and production pipeline defaults are unchanged. No paid generation,
new tracking, skin optimization or character export was performed.

## Controlled experiment

The baseline is `skeleton_posture/motion.npz`, source frames 84–167 at 24 FPS.
The same rig, camera, accepted tracks, held-out vertex identities and anatomical
parameterization are used. A local constrained fit adds explicit running
assumptions; this is not a learned motion model or a manually keyed replacement.

The seed's maximum forward foot excursions occur at left frames 104/132/158 and
right frames 116/144. Fitting alternating events gives 27.2 frames per stride,
with at most 1.2 frames residual. That cadence is evidence from an ambiguous
single-view reconstruction. The following are separately labeled **priors**:

- Touchdown 0.08 cycles after maximum forward excursion.
- Each leg supports for 36% of a cycle, leaving two brief flight phases.
- Swing clearance lower bound peaks at 10% of rest leg length.
- Common backward belt speed for in-place running, estimated from seed support.
- Arm/thigh opposition, restrained arm abduction and centered lateral posture.

The fit also penalizes joint acceleration and contact velocity mismatch. No
joint trajectory is prescribed, no skin strain objective is present, and no
loop is forced. Schedule inference rejects insufficient/irregular excursions;
these biped assumptions must not silently apply to jumps or quadruped bounds.

Two bounded, 360-step fits were run from the same baseline:

1. `skeleton_running_prior`: stance speed uses the ankle. This produced flight
   and a centered torso but left large surface contact speed residuals.
2. `skeleton_running_contacts`: velocity follows the same lowest boot material
   point across adjacent frames, including boot rotation, with stronger contact
   weighting. This is the selected review candidate. Contact point selection
   can change as the foot rocks; this is a discrete diagnostic, not a dynamics
   simulation or a guarantee against subframe slip.

## Saved evidence

Independent diagnostics reload saved transforms, compute boot bounds and source
errors, then serialize/reload BVH. Comparisons use the same inferred schedule.

| Diagnostic | Previous skeleton | Contact candidate |
| --- | ---: | ---: |
| Frames with both boots above 0.005 model units | 0/84 | 18/84 |
| Contiguous flight intervals | 0 | Six, each 0.125 s |
| Median lateral torso tilt | -6.49° | -0.35° |
| Maximum absolute lateral torso tilt | 8.05° | 0.59° |
| Support material-point speed residual, p95 / assumed belt speed, L/R | 78% / 198% | 9.9% / 8.8% |
| Joint acceleration p95, model units/s² | 26.74 | 11.78 |
| Joint jerk p95, model units/s³ | 827.84 | 337.85 |

Flight appears at source frames 90–92, 103–105, 117–119, 130–132, 144–146 and
158–160. Eighteen of the 23 scheduled flight frames exceed the clearance
threshold; transition frames need not exceed it. These are imposed-prior
outcomes, not independently verified airborne motion from the source video.

Source fidelity trades off against the new constraints:

| Held-out median rigid-point error | Previous skeleton | Contact candidate |
| --- | ---: | ---: |
| Left foot | 2.57 px | 4.00 px |
| Right foot | 3.33 px | 7.00 px |
| Left calf | 5.54 px | 8.21 px |
| Right calf | 17.54 px | 14.20 px |
| Left forearm | 28.38 px | 49.48 px |
| Left hand | 8.62 px | 26.77 px |

The arms visibly diverge from the source to satisfy the chosen motion prior.
The right arm still has no accepted observations and remains dashed in review.
The rig's unequal upper-arm lengths remain unresolved. Bone lengths stay fixed;
BVH joint-position roundtrip maximum error is 0.00000243 model units.

Front and side six-phase sheets were inspected. They show a more centered
torso, narrower arms and clearer foot separation, but static views and numeric
diagnostics cannot approve temporal style or dynamics. Review the videos:

- `motion_review_side_half_speed.mp4`: source and overlay above, previous and
  new side skeleton below, at half speed.
- `motion_review.mp4`: same comparison from the front at native speed.
- `running_comparison.json`, `kinematics.json`, `running_prior.json`: diagnostic
  values, inferred timing, assumptions and provenance.

No physical scale calibration, dynamic balance, self-collision, loop closure,
subframe contact qualification or mesh deformation approval is claimed. This
single case does not establish generalization. Keep this motion stage separate
from skin repair and retain explicit visual review before promoting the result.

## Reproduce and validate

```sh
.venv/bin/python -m experiments.recover_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_running_contacts --initial experiments/out/salvage_run_pilot/skeleton_posture/motion.npz --anatomical --posture --running --material-contact --steps 360
.venv/bin/python -m experiments.evaluate_salvage_skeleton experiments/out/salvage_run_pilot/skeleton_running_contacts
.venv/bin/python -m experiments.compare_salvage_running_prior experiments/out/salvage_run_pilot/skeleton_running_contacts experiments/out/salvage_run_pilot/skeleton_posture/motion.npz
.venv/bin/python -m experiments.review_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_running_contacts --baseline experiments/out/salvage_run_pilot/skeleton_posture/motion.npz --view side
.venv/bin/python -m experiments.review_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_running_contacts --baseline experiments/out/salvage_run_pilot/skeleton_posture/motion.npz
.venv/bin/python -m pytest tests/test_running_motion_prior.py tests/test_salvage_arm_frame.py -q
```

Seven focused tests pass, covering cadence, alternate support/flight, invariance
to world heading/translation, abstention on absent cadence and arm frame behavior.
These do not test visual quality or generalization to unseen animation types.
