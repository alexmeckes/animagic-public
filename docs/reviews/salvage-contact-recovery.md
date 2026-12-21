# Salvage root/contact recovery

The retained bounded recovery materially improves the landing and ending, but the
animation remains rejected for delivery. It gets the character onto the ground
and removes the endless floating finish. Head/arm pose, reaching fidelity, some
floor penetration and mesh crossings still need work. This is an integrated
post-inference workflow improvement, not a qualified general animation solver.

Reviewed by Codex agent, 2026-09-13. No user acceptance is inferred.

## Cause and workflow change

The previous MoCapAnything output was explicitly root-relative. Its decoder adds
the rest hip position to the predicted pose and reports that world travel/floor
contacts are not recovered. This was the main reason the fall stayed suspended.

The new optional `recover` stage fits world root translation and bounded local
rotation corrections from the existing checked image landmarks and support
intervals. It runs between decode and skeletal export. A separate
`recover_review` stage creates the source-overlay skeleton review before export.
The shared exported-motion and review gates remain authoritative. See
[the stage contract](../contact-recovery.md) for configuration and limitations.

The prepared original SkinTokens rig, skin weights, AI source video, camera and
GPU prediction stayed fixed. No new GPU inference, video generation or rigging
ran. Completed inputs, features, prediction and decode were reused through their
byte-hash/cache contracts. The character and action remained Salvage's natural
forward fall with a prone one-shot ending.

## Evidence and bounded trials

The fit uses 88 existing checked source labels; 41 labels at source frames 8, 38,
60 and 105 stay outside optimization. These are development holdouts previously
seen in other experiments, not fresh generalization data. Some labels are
inferred joint centers beneath clothing and others approximate surface regions.
The camera's persistence through the AI video remains an assumption.

The same prior checked support intervals cover early near-foot support, two
hand-contact intervals and belly support after impact. The final pose is explicitly
held from source frame 90; the solver did not discover contact phases or the stop.
Far-leg depth and leaf-joint orientation remain underconstrained.

Each trial uses 300 Adam steps and up to 80 LBFGS iterations. Best checkpoint
selection uses only its training objective. No held-out coordinate selects a
checkpoint. Independent evaluation can reject the resulting fit.

1. **Bounded corrections:** retain inferred pose, fit root and selected local
   corrections, use full-mesh floor loss and declared region minimum heights.
   This is the retained recipe for further development.
2. **Broader rotation/head bundle:** replace conservative component bounds with
   an isotropic angle bound and loosen head/hand correction limits. This failed
   the known-control thresholds, so no actual-fall run used that bundle.
3. **Broadside hand support only:** restore the validated bounds and add supported
   hand thickness constraints. The known control reproduced the original result,
   but the actual fall's source agreement and floor error regressed. This remains
   an optional experimental constraint, off in the retained recipe.

The first trial's numerical fit was unintentionally executed twice after a
skeleton-review projection-shape error. Both saved rotation/position arrays were
verified exactly identical. The review was then resumed from the saved numerical
result, with both failures retained. This was a duplicate execution, not a search
or changed objective. A regression test covers time/joint-array projection, and
numeric recovery and visual review now have separate cached stages to prevent
that retry behavior. The final palm-only run exercised the separated stages.

## Known 3D control

The control uses a frozen authored articulation sequence, independently grounded
by translating its lowest actual mesh vertex to the floor at each frame. Exact
sparse geometric projections and known single-frame support heights provide
observations. A translated and four-degree root-rotated initializer supplies a
known error. This tests world-placement recovery through changing poses; it is
not an independently captured natural fall or a physical simulation. The
inherited fall-video reference in the control profile is not consumed by the
geometric control; `known-truth.npz` supplies its actual truth.

| Measurement | Validated bounded solve | Rejected broader rotation bundle |
| --- | ---: | ---: |
| Correct-start maximum joint change | 4.54e-9 rig units | 4.53e-9 |
| Initial mean 3D joint error | 0.09951 | 0.09951 |
| Recovered mean 3D joint error | 0.01240 | 0.02070 |
| Recovered mean root error | 0.00815 | 0.01500 |
| Held-out image mean error | 4.49 px | 11.02 px |
| Pinned control decision | Pass | Fail |

The bounded solve reduces mean 3D error 87.5%. The control thresholds require
correct-start preservation, mean joint error below 30% of the initializer,
mean root error below 0.01 rig units and held-out image mean below 5 px. The
palm-only variant reproduced the bounded control's numbers exactly; its extra
flatness constraint was not imposed on the control's single-vertex supports.
A separate unit fixture verifies that broadside support rejects a tilted patch
whose lowest point already touches the floor.

## Actual fall comparison

The following geometric measurements evaluate all variants at the same 120 native
source times, 24 FPS, before export. Distances are rig units, not certified meters.
The old decode is resampled without imposing the new ending for this comparison.

| Measurement | Root-relative baseline | Retained bounded recovery | Broadside-hand trial |
| --- | ---: | ---: | ---: |
| Fit-label mean error | 84.59 px | 29.31 px | 31.19 px |
| Held-out mean error | 84.59 px | 49.37 px | 53.53 px |
| Held-out maximum error | 160.37 px | 113.59 px | 129.15 px |
| Reaching frame 38 mean error | 56.65 px | 41.90 px | 62.08 px |
| Landing frame 60 mean error | 97.16 px | 69.62 px | 69.85 px |
| Ending frame 105 mean error | 122.03 px | 40.09 px | 41.84 px |
| Maximum full-mesh floor penetration | 0.05287 | 0.00559 | 0.00597 |
| Final-second peak surface speed | 0.32792 units/s | 0, imposed ending | 0, imposed ending |
| Final root height | 0.33135 | 0.15630 | 0.15779 |
| Supported belly mean absolute floor gap | 0.1859 | 0.0004 | 0.0011 |

The retained output improves held-out mean error 41.6% and floor penetration
89.4%. All four development holdout frames improve over the raw decode. Unlike
the earlier absolute-curve trial, its reaching frame does not regress relative
to the original decode, though it still differs visibly from the source.

Broadside constraints make the hand regions flatter, but mean source error and
reaching error worsen. That tradeoff is retained rather than hidden. They also
remove the bounded trial's sampled right-arm/body crossings; neither variant
passes full delivery gates, so this is not an unqualified winner on every metric.

## Actual export and remaining failures

Both recovered animations export 120 frames at 24 FPS. The shared gates reimport
and evaluate 477 sample times, including quarter frames. For the retained result:

- Ordered-corner export roundtrip passes: maximum 0.0000436% of the world diagonal.
- The imposed ending passes the shared settled-end check.
- All 21 checked palm observations remain visibly rendered. Their held-out mean
  errors improve from 96.78/115.39 px to 51.85/67.28 px, but still fail the pinned
  per-row 18 px tolerance. Visibility is not the remaining main source problem.
- Sampled right-arm/body crossings occur at 10/477 times, versus none in the raw
  fall's declared pairs. Inter-leg crossings occur at 52/477 times. Each leg/body
  pair crosses throughout; prior rest controls already showed some of those
  intersections in the prepared rig. Existing defects are not waived.
- Peak floor penetration is 0.409% of the diagonal; the strict 0.05% gate fails.
  Abrupt-acceleration and exact rig/vertex-correspondence checks also still fail.
  glTF seam splits remain separate from the passing ordered-surface roundtrip.

The alternate broadside-hand trial has no sampled arm/body crossings and 47/477
inter-leg crossing times, but poorer source error and 0.437% peak floor penetration.
Its zero arm-crossing result does not override those regressions or qualify the
unchanged skin. No containment, continuous-time collision, target-engine, hidden
3D or generalization pass is claimed.

## Artifacts and review

The retained diagnostic is in `experiments/out/salvage_contact_recovery/`:
`comparison.mp4` and `comparison-slow.mp4` show the source, old output and retained
recovery. `other-view.mp4` and its slow version show the same reconstruction from
another camera. All four media files fully decode to 120 frames, with 5/10-second
normal/slow durations. Source timing is native 24 FPS; the older 12.8 FPS render
is sampled by time rather than by matching frame indices.

Agent visual review inspected the source-camera and alternate-view phase sheets
from the actual reimported GLB. The landing is markedly closer to the floor and
the ending stays still. The catch remains stiff, hands are insufficiently flat,
head orientation differs from the source and the legs remain imperfect.
Continuous playback was not independently observed; frame inspection and complete
media decoding are distinct checks.

The retained concept is
`natural-fall-bounded-contact-recovery--side--mocapanything--one-shot`. The
alternative is `natural-fall-broadside-hand-support--side--mocapanything--one-shot`.
Both keep `summary.export` empty. Numeric status is `needs_review`; agent review
rejects delivery while retaining the first as the preferred development baseline.
The comparison choice is not user acceptance.

`comparison-metrics.json`, per-attempt optimization/evidence files, known-control
results, shared quality reports, `reviews.json` and final validation hashes retain
both improvements and failures. Forty-two targeted tests cover recovery contracts,
held-out isolation, fixed inactive joints/lengths, overlay projection, support
shape, existing export gates and workflow behavior.

Next work needs a source-faithful catch/upper-body pose while preserving the
recovered root and support. The failed bound relaxation shows that simply adding
pose freedom can lose 3D recovery; a successful control and saved-case regression
are required before changing it again. Automatic source annotation and phase
inference also remain unfinished.
