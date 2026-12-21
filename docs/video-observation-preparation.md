# Reviewable video observation preparation

`prepare-video-observations` adds a local preprocessing stage before authored
motion fitting: a few explicitly identified source points → bidirectional optical
flow → missing/conflicting spans and review video → explicit admission of checked
points. Optional jump phase proposals are diagnostic and never rewrite a recipe.

This is a sparse-seed annotation assistant, not an automatic anatomical detector.
It does not infer hidden limbs, camera calibration or a complete action template.
It runs locally with OpenCV; no fal, SkinTokens or GPU call is made.

## Commands

Install the optional `observations` dependency group if OpenCV is absent. From the
repo root, with the saved source available:

```sh
.venv/bin/animagic prepare-video-observations profiles/observations/salvage-jump.json NEW_OUTPUT
.venv/bin/animagic admit-video-observations NEW_OUTPUT/proposals.json decisions.json reviewed.json
```

The strict preparation profile pins the video hash, frame count, FPS, native
resolution, reviewed seeds, reserved frames, tracking policy and assumptions.
Only fit points may seed tracking; reserved coordinates are never inputs.

Outputs are `proposals.json`, annotated `review.mp4` and `review-sheet.jpg`.
Green markers are input seeds; amber markers are unreviewed proposals. Missing
landmarks are listed in red. All coordinates in the report use native pixels,
even though tracking and preview can run at a smaller resolution.

Tracks stop at their first failed forward/backward check or changed seed-patch
appearance. They also have a bounded age. Independent seed paths that disagree
create a gap rather than an averaged target. These are consistency heuristics,
not calibrated confidence or proof of correct anatomical identity. Blank features,
occlusions, material changes and moving silhouettes remain difficult.

## Admit reviewed observations

Inspect the original-source overlay at the frames you intend to use. Write a
review decision with the exact proposal hash, a reviewer, a concrete reason and
individual accepted IDs, for example:

```json
{
  "proposals_sha256": "<SHA256 of proposals.json>",
  "reviewer": "<person or agent who inspected the source>",
  "reason": "<what was inspected and the remaining uncertainty>",
  "accepted_ids": ["crown:10", "L_toe_surface:28"]
}
```

Admission rejects missing, unknown, duplicate or reserved IDs and changed source
or proposal hashes. It writes ordinary strict fitter `labels` only for the named
reviewed points. Raw proposals have a different schema and cannot be used directly
as fitter annotations. Review does not require a new user permission request;
an agent can inspect and record evidence within the authorized task scope.

Keep reserved reference labels separate and unchanged during optimization. When
combining admitted points with manual fallbacks, record which points came from
which source and pin the resulting file in the action recipe. Do not call the
result fully automatic, or equate fewer point placements with measured time saved.

## Phase proposals and limits

`plain-background-jump` assumes one colored/dark actor on a fixed bright neutral
background and grounded beginning/ending quarter-seconds. It uses silhouette
height relative to endpoint ground registration to propose flight boundaries and
apex, and low terminal image activity to propose settling. Other footage should
use `phase_mode: none` until a suitable method is implemented.

These are projected-image hypotheses. Foot extension, actor turning, root travel,
shape changes and shadows can invalidate the ground model. The proposed windows
are heuristic review windows, not statistical confidence intervals. The saved
jump **fails the phase comparison**: takeoff30 versus reviewed24, apex37 versus34,
landing41 versus44. Settling97 versus the authored recovery knot76 measures a
different property and is not a reliable replacement either. Keep reviewed
phases; do not relax the windows until a score passes.

## Saved jump result

Four source frames supplied22 seeds, versus48 fit point placements in the earlier
manual setup. At48 excluded manual reference points, tracking proposed25, left23
missing, and landed within the existing32px annotation radius on24 of the25.
Mean error over available predictions was13.71px; the worst was46.09px.
On24 common points, optical flow averaged13.76px versus47.46px for linear
interpolation. Missing difficult points are reported and never counted as success.

The left hand had zero coverage at its nine excluded reference observations.
Nose tracking also drifted when the actor changed heading. After source-overlay
inspection,12 non-reserved proposals were admitted; nose44 was rejected and gaps
retained manual input. Thus the assisted fit used12 tracked +36 manual fit points,
with22 original reserved observations and the original phase timing unchanged.
This replaces25% of the fit point placements, not25% of the entire workflow.

The same bounded fit converged in10 solver evaluations. Reserved-frame mean
motion error changed27.96 →27.63px; worst changed104.95 →103.47px. Floor penetration
remained about0.000155 rig units and maximum edge stretch about6.925. Existing
motion/skin/Blender/engine limitations remain; no new visual animation acceptance.

[Full trial review](reviews/salvage-observation-preparation.md).

## Optional hand gap recovery

`reacquire-video-hands CONFIG BASELINE_PROPOSALS NEW_OUTPUT --point L_palm --point R_palm`
tests local feature groups in place of a single tracked center for missing hand
slots. Supply the actual seeded identity names explicitly. It compensates patch
rotation/scale, rejects inconsistent paths and shared-hand candidates, and preserves
every existing observation. Same reviewed seeds and temporal budget; no remote job.

The [saved jump trial](reviews/salvage-hand-reacquisition.md) adds13 left-hand samples
in the recovery after landing, but only one additional excluded manual reference
becomes available. Early/airborne gaps remain. This is backward extension from an
existing later seed, not an independent hand detector. New samples still require
explicit admission; reserved samples cannot enter fitting. It does not alter the
existing manually reviewed phase timing or animation.
