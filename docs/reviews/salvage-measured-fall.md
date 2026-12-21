# Shared measurement gates and fresh Salvage fall

The measurement integration passed its controls. The fall is rejected. The
character tips forward but stays above the ground instead of completing the
source's hand catch and prone finish. The measured hand-placement errors, ending
motion and existing rig defects agree with that visual assessment.

## Scope and provenance

Date: 2026-09-13. Reviewer: Codex agent; no user acceptance is inferred.

This is novel-motion video reconstruction on `salvage-conditioned-tumble`.
One new local MPS float32 MoCapAnything inference ran on the existing five-second
natural-fall AI video. It used the existing prepared SkinTokens rig, geometric
rotation decoding, skeletal GLB/BVH export, and the new shared measurement gates.
No remote GPU, new SkinTokens rigging, new video generation, skin changes, arm
repair, upright walk prior or optimization sweep ran. The experimental crotch
weight patch used in the saved walk controls was not promoted into this rig.

Feature extraction's worker took 8.03 s; the prediction worker took 4.43 s,
including 1.72 s of model inference. Model loading and startup are included in
worker time, not inference time. This does not benchmark the remote SkinTokens
startup path.

The immutable source, rig, runtime, profile and regression references are in
`experiments/out/pipeline_measurement_gates/fall/protocol.json`. The new concept is
`runs/salvage-conditioned-tumble/concepts/natural-fall-shared-measurement-gates--side--mocapanything--one-shot`.
Its manifest retains every inference/decode/export attempt and actual device.
The final hash list and agent review records pin the produced files and media.

## What was integrated

[Shared measurement gates](../measurement-gates.md) now run inside export quality,
including saved-concept rechecks. They measure full triangles for declared surface
pairs at exported keys/subframes, visible source-region coverage and pixel error,
fit/held-out metrics, and optional baseline common-visible regressions. Missing,
stale or mismatched evidence prevents approval. Review fingerprints include the
profile, dependent inputs, implementation and measurement reports.

No repair solver was promoted. The hypothesis here was that the workflow can
measure and reject the known failures consistently, then assess a fresh fall.
The original prepared rig remains unqualified; the explicit diagnostic override
permits producing evidence but does not approve its skin or anatomy.

## Integration evidence

37 targeted tests passed across measurement, export-quality, MoCapAnything and
workflow review modules. Coverage includes full-body occlusion, missing-observation
accounting, common-visible regressions, changed evidence hashes, invalid
profiles/timing, saved-profile reuse, stale reviews and withheld exports.

Five saved cases went through the production measurement functions:

| Saved case | Collision gate | Visibility/fidelity gate | Result |
| --- | --- | --- | --- |
| Known clear arm motion | Pass | Pass | These measurements pass; no claim about unknown depth |
| Old solver starting from the clear control | Fail | Fail | Reject |
| Finite-contact recovered control | Pass | Fail against exact baseline | Reject full qualification; contact-only success remains separate |
| Saved walk before local repair | Fail | Fail | Reject |
| Saved walk after local repair | Fail | Fail | Reject |

For the rejected repaired walk, the shared source gate reproduced the important
failure: six newly missing near-hand fit observations, three newly missing
near-hand held-out observations, and two newly missing far-hand fit observations.
On the 12 common-visible near-hand held-out observations, mean error worsened
from 10.42 to 13.54 px. This cannot be disguised by dropping the missing rows.

A separate GLB fixture has four clear stored key poses but crosses between them.
The actual reimport check sampled 13 poses and detected crossings at indices
2, 6 and 10; checking only the four keys would miss all three. This tests exported
interpolation, separately from replaying the saved controls' dense FK caches.

The fresh fall was then rechecked through `check_concept_motion` without supplying
a new profile. Both gates ran again using the persisted profile; video, input,
feature, prediction, decode and skeletal stage records remained unchanged.

## Fall evidence and results

The fall contains 64 keys at 12.8 FPS, inspected at 253 exported sample times.
The complete triangle partition has left/right arms, left/right legs and remaining
body, with all ten cross-region pairs checked. Unlike the earlier arm-only torso
crop, this includes all remaining body/clothing faces. Within-region folds and
volume containment are still outside this check.

Source evidence consists of 21 previously agent-checked visible palm proxies:
14 fit and seven held-out rows across 12 native video frames. Their original
18 px uncertainty radii were retained. The protocol's prose says 22 observations;
that is a counting typo—the pinned profile and executed checks contain 21.
These are approximate palm/surface correspondences, not exact rendered centroids
or observed skeleton joints. No fit in this run consumed these evaluation labels.
Near/far identity and persistence of the original source camera are assumptions.

| Measurement | Result |
| --- | --- |
| Source observations visibly rendered | 21/21; no missing palms in this fall |
| Near/left hand held-out mean error | 96.78 px, outside the 18 px per-row radius |
| Far/right hand held-out mean error | 115.39 px, outside the 18 px per-row radius |
| Arm/body and arm/leg crossings | None in the declared sampled pairs |
| Left/right leg crossings | 18/253 sample times |
| Each leg versus body | Crossings at 253/253 sample times |
| Rest-pose control | Six left-leg/body and seven right-leg/body crossing pairs already exist |
| Peak inferred ground penetration | 3.896% of rest world diagonal |
| Ending peak vertex speed | 23.994% of diagonal/s; fails the existing 1%/s settled-ending limit |
| Ordered-corner export roundtrip | Pass; maximum 0.0000508% of diagonal |
| Exact rig/vertex correspondence | Needs review: GLB splits two vertices; this is separate from surface roundtrip |

Rest intersections are not waived and are not all attributed to the motion model.
The additional inter-leg crossings and source/landing failures remain visible.
Likewise, visible palms do not establish correct palm depth, orientation or floor
support. The output needs whole-body/root placement and landing support recovery;
an arm-visibility correction alone cannot make this fall believable.

The original floor/sole heuristics remain diagnostic, not a validated fall-phase
model. The action is allowed to rotate its torso and land on hands/body; no
upright constraint or standing-foot support schedule was imposed.

## Reviewed artifacts and decisions

`experiments/out/pipeline_measurement_gates/fall/comparison.mp4` shows the actual
AI source, the reimported GLB in the source camera and an alternate view of that
same reconstruction. `comparison-slow.mp4` plays at half speed. Each has 64 decoded
frames; durations are 5 and 10 seconds. The source panel maps the conditioning
video's 12.8 FPS sample indices back to the native 24 FPS video; it does not reuse
the derivative's frame numbers as native indices. The other view supplies review
visibility, not additional observed motion.

Phase sheets, normal/slow videos, the actual source-camera/other-camera render context,
measurement reports, rest control, recheck validation and media validation remain
beside the run. Numeric status is `needs_review`; agent motion, deformation,
playback and visual reviews reject this exact output. Engine playback is unchecked.
`summary.export` stays empty and diagnostic files remain available in
`candidate_export`. See the concept's `reviews.json` and `workflow.json` for
artifact hashes, reviewer identity, reasons and persistent rejection.

The next substantive motion change should address whole-body placement and
support through the fall's catch/landing phases, using these gates to catch
regressions. It needs its own bounded test; this task did not implement that repair.
