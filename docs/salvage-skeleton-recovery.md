# Salvage motion-only review

Measurement correction (2026-09-10): historical “torso tilt” figures below
measure only Spine02 in its own heading. They do not establish whole-body
uprightness. See the [whole-body repair](salvage-whole-body-posture.md) for
common-frame pelvis/spine/head and actual skinned-centerline measurements.

Update: the next [running-prior test](salvage-running-prior.md) is complete. Its
current review candidate is `skeleton_running_contacts`, compared against
`skeleton_posture`. Both remain unapproved. The account below describes the
original motion-only diagnostic.

This follows the user's rejection of the conditioned run. The review candidate
is `experiments/out/salvage_run_pilot/skeleton_posture`; it is **not an accepted
run or an approved mesh animation**. The new synchronized comparison is
`motion_review.mp4`, with a slower `motion_review_half_speed.mp4` for inspection.

The four panels show the source, the new skeleton projected onto the source,
the rejected motion's front skeleton, and the new front skeleton. Cyan denotes
left limbs and amber denotes right limbs. The dashed right arm is inferred,
not recovered from trusted observations. Front and source views use fixed
calibrated cameras. The body surface cannot hide joint motion in this review.

## Controlled change

The test uses the existing Salvage rig, source video and accepted point tracks.
It fits 84 source frames, 84–167 at 24 Hz, with the previously selected 114–141
cycle shown in the contact sheet. It preserves point identities and holds out
every fifth vertex identity from optimization. Those are held-out tracks from
the same take, not independent animations or ground-truth 3D poses.

Helper influences are aggregated into primary anatomical segments to assign
rigid observation points. Confidence must be at least 0.65; existing visibility
and rejection masks remain in force. The fit optimizes body, leg and arm motion
together, using fixed segment lengths, anatomical ranges, temporal regularity
and a soft below-floor penalty. Clothing strain, old fixed stance targets and
forced loop closure are absent. The surface is not deformed or exported.

Three bounded trials were saved:

1. `skeleton_recovery`: freer anatomical ranges recover knee action and reduce
   source projection errors, but shoulder abduction reaches about 57 degrees.
2. `skeleton_anatomical`: restricting shoulder abduction to 28 degrees exposes
   a compensation: median lateral torso tilt grows to about 17 degrees.
3. `skeleton_posture`: an explicit lateral-posture guard limits that compensation
   to about 8 degrees maximum, while preserving the larger knee action. This
   trades projection accuracy for a more plausible front-view posture.

All of those are model assumptions. The far arm has no accepted observations.
A 14-source-frame shifted left-arm prior supplies its motion. The right leg
uses a related prior when fewer than 12 trusted right-leg observations exist;
there are no directly owned right-thigh observations and sparse calf evidence.
The right foot has substantially more evidence. These distinctions must remain
visible in subsequent evaluations.

## What the test establishes

On the same central 28 frames, knee peaks change from approximately 31/18 degrees
in the rejected motion to 72/67 degrees in the new candidate. Bone lengths remain
constant to numerical precision. Independent BVH serialization/reload agrees
with saved joint positions within 0.0000023 model units.

Held-out rigid-point projection errors over the 84-frame excerpt:

| Region | Rejected motion | New candidate |
| --- | ---: | ---: |
| Left foot | 38.59 px | 2.57 px |
| Right foot | 56.87 px | 3.33 px |
| Left calf | 34.66 px | 5.54 px |
| Left hand | 66.59 px | 8.62 px |
| Left forearm | 73.48 px | 28.38 px |

This is evidence of better agreement with the observed tracks, not proof of
correct 3D motion. The new take is not loop-closed, unlike the repeated rejected
cycle, so this also reflects freedom to follow changes across the source take.

The decisive unresolved result is **no clear airborne phase**: there are zero
frames with both rigid foot proxies more than 5 mm above the assumed floor.
Very small clearances are not counted as convincing flight. The new skeleton
can match the video much better while still failing to establish the requested
energetic run in 3D. Skin fitting cannot fix that ambiguity.

Further limits: lateral tilt still has a roughly -6.5-degree median bias; the
right arm is inferred; the rest shoulder-to-elbow lengths differ by about 22%;
self-collision, dynamic balance, contact slip and skinned deformation are not
qualified. The assumed floor and rigid segment assignments are not observed
ground truth. Do not promote this to a finished run based on projection scores.

## Next decision

Review the skeleton's whole-body motion before reintroducing the character
surface. The remaining work belongs to motion recovery: running support/flight
timing, persistent lean and missing far-side evidence. A whole-body 3D motion
prior or additional reliable observations should be tested against these
failures. More cuff or skin-weight optimization is not the next step.

## Reproduce

```sh
.venv/bin/python -m experiments.recover_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_recovery
.venv/bin/python -m experiments.recover_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_anatomical --anatomical
.venv/bin/python -m experiments.recover_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_posture --anatomical --posture --initial experiments/out/salvage_run_pilot/skeleton_anatomical/motion.npz --steps 240
.venv/bin/python -m experiments.evaluate_salvage_skeleton experiments/out/salvage_run_pilot/skeleton_posture
.venv/bin/python -m experiments.review_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_posture
```

The final trial completed optimization and saved motion before a report-assembly
variable collision. The collision is fixed; the report was rebuilt independently
from saved transforms. A one-step smoke test exercises that corrected path.
No generation, tracking request or remote GPU execution was used.
