# Shared workflow changes and Salvage restart

This implements the user-requested workflow changes and a fresh diagnostic replay
of the original Salvage prepared rig, saved run video and tracking cache. The
original files and all previous experiments remain unchanged.

## Shared behavior

- `check-rig --profile` executes explicit anatomical-chain probes for lift,
  bend, push-off, landing and twist. It skips twist-helper branches when selecting
  joints and saves exact probe motion, both-side surface sheets and per-limb
  deformation results. The generic inferred profile is still available.
- `recover_views` is shared by production tracking recovery, the local replay
  command and numerical controls. It saves first-pass, refined and final motion
  separately. Deformation is evaluated after motion fitting; no mesh-strain loss
  can improve the recovery objective by suppressing the action.
- Character profiles can supply explicit hinge axes/limits, helper regularization
  and whole-body lateral posture constraints. The first-pass inferred hinge axis
  cannot override a declared anatomical hinge in refinement. These constraints
  are **opt-in experiments**, not new universal defaults or hidden-motion truth.
- Observation gaps become unresolved items in the candidate's workflow report.
  Anatomical bounds do not fill missing actions. No validated general hidden-limb
  motion prior has been delivered by this change.
- Production and local export rechecks apply hash-bound workflow review status.
  `technical_status` and `technical_export` preserve numeric eligibility;
  `candidate_export` keeps the diagnostic accessible. Final `export` is withheld
  until rig/technical checks pass and source, motion, deformation, playback,
  engine and visual reviews have matching evidence. This is a review record, not
  automatic semantic judging or a new user permission requirement.
- `review-animation` records who inspected which exact inputs and outputs and
  why. Changed inputs invalidate acceptance. Rejection of unchanged output bytes
  survives rechecking and changed sidecar files. Historical review entries remain.
- Changed recovery implementation/profile bytes invalidate cached IK and its
  downstream outputs. Source video and tracking stages can remain cached.

## Reusable local commands

```sh
animagic check-rig salvage-pear --profile profiles/salvage-biped-run.json
animagic benchmark-recovery RIG.npz KNOWN_MOTION.npz CAMERAS.json NEW_DIRECTORY --hidden-region R_Thigh --profile profiles/salvage-biped-run.json
animagic replay-tracks RIG.npz RIGGED.glb TRACKS.npz CAMERAS.json NEW_DIRECTORY --source-video SOURCE.mp4 --profile profiles/salvage-biped-run.json
animagic review-animation CONCEPT_DIRECTORY visual rejected --reviewer NAME --reason 'Observed failure and reviewed artifact'
```

`replay-tracks` starts from neutral and defaults to stopping after failed rig
qualification. `--diagnostic` explicitly permits a local candidate export without
approving the rig. New output directories are required to protect baselines.
The replay uses saved tracking, so it measures recovery/export rather than new
video generation or tracker performance. Original mask provenance is preserved;
the replay command honors recorded rejections. This policy remains opt-in in the
older `concept` path until saved-case fidelity regressions justify promotion.

The benchmark's known motion must explicitly name matching bones. Its all-point
projection case is an idealized numerical control, including points occluded in
a real image. Gap and absent cases remove every observation with any influence
from the target limb, including mixed boundary vertices; removed coordinates are
zeroed before the solve. Truth never initializes or constrains recovery. This
isolates the solver. The existing `validate` path remains the rendered-video/
tracking benchmark; these exact projections do not replace it.

## Frozen Salvage trial

Evidence directory: `experiments/out/salvage_pipeline_restart/`.

1. Reimport and qualify the original `runs/salvage-pear/rig/rigged.glb` with the
   explicit profile. Both leg regions fail deformation probes before video fitting.
2. Use the saved independent run as a numerical motion fixture on the original
   rig, with matching joint convention. It remains unapproved as deckhand motion.
   Run observed/gap/absent cases for baseline and profile, 36 frames, 500 fixed
   vertex queries, 150 iterations per pass and two passes. No cleanup or strain loss.
3. Replay all original run frames from neutral, with the original binding and
   cameras. Both baseline and experimental profile use the same recorded rejection
   masks, two 300-iteration passes, and no cleanup or forced loop. This differs from
   the historical pilot's soft rejection policy; the two fresh variants isolate
   the profile change. Export/reimport both candidates and compare fixed cameras.

A first benchmark attempt completed its first solve but exposed a missing default
frame map in the new wrapper. It is retained in `benchmark/failure.json`. The
wrapper was corrected and an integration regression added; the completed numerical
trial is `benchmark_v2`. This was an implementation retry, not a parameter search.

## Known-motion result

Mean target-limb vertex error, percent of rest-mesh diagonal:

| Observation condition | Baseline | Profile |
| --- | ---: | ---: |
| Observed | 2.69 | 3.34 |
| Middle-third gap | 4.16 | 5.47 |
| Entire limb absent | 10.09 | 9.66 |

The profile worsens unaffected-vertex error in all three cases (5.00→5.51,
4.98→5.26, 5.23→5.59). It also worsens mean joint-position and rotation error.
The small absent-limb improvement does not justify promotion. All six candidates
still need mesh review. This result rejects the bundled constraints as a general
improvement; it does not establish which individual term caused each regression.

Numerical qualification/review machinery is retained. The experimental motion
profile is available for the requested diagnostic comparison, with **no shared
solver-default promotion**. No new remote generation or tracking was submitted.

## Original-input replay result

Both full 192-frame (8-second) replays completed from neutral. Original skin,
source video and camera/tracking inputs remain byte-identical. The baseline has
no motion profile; the second is the declared experimental anatomy/posture bundle.
The profile's median pelvis lateral angle changes from -5.48° to -0.14° and
maximum mesh pelvis–chest lean from 15.41° to 3.02°. The torso is visibly more
centered in the inspected matched frames.

The whole run is unsuccessful. The far arm stays near its rest pose; constraints
do not infer its missing action. Both exports still fail leg deformation and
penetration. Inferred leg-region peak strain changes from 135.3%/158.7% to
94.1%/91.6%, still far above the 25% review trigger. These regions are labeled
`CalfTwist02` by the legacy skin-based detector; they are not anatomically certified
boot regions. Floor penetration changes from 4.43% to 3.18% of rest diagonal.
Knee X rotation ranges change from approximately -19°…45°/-21°…44° to
-0.06°…69°/-0.01°…45°, so backward flexion is reduced but left/right action remains
unequal. Exact-export errors remain below 0.000056% of rest diagonal in both runs.

Source fidelity evaluated on the same frozen accepted tracks and actual exported
mesh is 2.13 px baseline versus 2.74 px profile, median over the full take. These
are in-sample projections, not independent 3D accuracy. Global medians cannot
certify the unobserved arm. Direct-bone coverage also has no dominant vertices
for some anatomical joints because helper bones own the skin; this is mapping
uncertainty, not proof that the corresponding body part was never visible.

Codex inspected matched front/side frames 84, 100, 116, 132, 148 and 164, plus the
original rig probe sheet. Visual and deformation decisions are **rejected** for
both new candidates, recorded using the shared review mechanism. The user has
not reviewed or accepted them. The normal and half-speed videos decode; no
continuous visual playback, loop closure or game-engine review is claimed.

- [Full before/after replay](../experiments/out/salvage_pipeline_restart/review/comparison.mp4)
- [Half speed](../experiments/out/salvage_pipeline_restart/review/comparison_half_speed.mp4)
- [Saved comparison sheet](../experiments/out/salvage_pipeline_restart/review/comparison_sheet.png)
- [Completion and hashes](../experiments/out/salvage_pipeline_restart/completion.json)
- [Known-motion result](../experiments/out/salvage_pipeline_restart/benchmark_v2/report.json)
- [Source fidelity](../experiments/out/salvage_pipeline_restart/source_fidelity.json)

The test completes the requested restart comparison. It does not deliver a
qualified binding, a validated general hidden-limb motion prior or a finished
animation suite. Next work must supply a complete-body motion prior tested
against retained truth and qualify the binding independently; another local
posture adjustment would not address the missing action.
