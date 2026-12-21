# Salvage reference-pose consistency calibration

**Decision: retain the diagnostic; reject a fixed-offset correction as a shared
pipeline default.** Codex review, 2026-09-12. Neutral recovery improves strongly,
but reaching/prone mesh fidelity regresses and the walk retains incorrect head
orientation and contacts. No user acceptance is inferred.

## Hypothesis and workflow location

The [exact neutral test](salvage-neutral-recovery.md) showed incorrect joints from
the unchanged reference image. This trial asks whether that error is a constant
per-joint offset transferable to other poses. It uses the same Salvage SkinTokens
rig and saved predictions, with no new video, GPU inference, model training,
skin fitting, hand-authored poses or parameter sweep.

The correction runs **after image-to-joint inference and before rotation decoding**:

```text
bias[j] = mean(predicted_neutral[calibration_frames, j]) - true_neutral[j]
corrected[t, j] = predicted[t, j] - bias[j]
corrected joints -> unchanged geometric decoder -> unchanged skin
```

All quantities use common armature coordinates. This is post-inference joint
calibration, not a learned-model improvement or an enabled production stage.
It assumes pose-independent additive error for a fixed rig/camera/input setup.

## Calibration and evaluation

- Current neutral: first 32 of 64 frames calibrate; last 32 evaluate. The same
  correction transfers to the saved walking prediction without new targets.
- Saved articulated controls: first eight of 16 neutral frames calibrate each
  view separately. Remaining neutral frames evaluate calibration; all frames
  of arms-lowered, elbow-bend, left-step, forward-reach and prone-reach poses
  are excluded from calibration. Two views give ten articulated cases.
- The articulated cohort uses its earlier exact-alpha crops/16-frame runner;
  current neutral/walk use integrated RMBG/64-frame inference. Each uses its
  matching neutral prediction. This evaluates the same correction method
  within each cohort, not identical end-to-end conditions or unseen-camera transfer.
- Neutral truth and articulated joints/rotations come from saved rig poses.
  Walking has no known 3D truth. The floor is the rest mesh bottom; treadmill
  velocity and actual support intervals remain unknown.

The evaluation frames/poses are excluded from this calibration, but these are
reused development cases, not a fresh independent benchmark. Neutral frames
repeat the same image, so their holdout is not unseen-pose validation.

## Results

Known-pose distances are in rig units; mesh errors compare corresponding
vertices after applying the same binding to known versus decoded motion.

| Metric | Before | After |
| --- | ---: | ---: |
| Neutral excluded-frame joint mean | 0.06106 | 0.000621 |
| Neutral excluded-frame mesh mean | 0.08824 | 0.001060 |
| Neutral excluded-frame head orientation error | 37.82° | 0.49° |
| Ten articulated cases: raw joint mean | 0.07235 | 0.05751 |
| Ten articulated cases: decoded joint mean | 0.07200 | 0.05188 |
| Ten articulated cases: mesh mean | 0.08995 | 0.09184 |
| Side forward-reach mesh mean | 0.06240 | 0.14340 |
| Three-quarter prone-reach mesh mean | 0.13027 | 0.19082 |
| Side forward-reach head orientation error | 24.21° | 65.95° |
| Three-quarter prone-reach head orientation error | 35.26° | 102.74° |

Decoded joint error improves 28% averaged across the ten articulated cases,
and improves in nine of ten cases. Mesh mean error worsens 2.1% overall, with
regressions in forward reach and prone reach from both views. Reduced joint
distance does not establish correct rotation or appearance. The summary's
`mesh_max` aggregate is the mean of case maxima, not a global maximum.

On the walk, sampled views show a more upright opening and less torso collapse,
but the head rolls/turns sideways as the arms and legs move. The change does not
match the source consistently. Foot-height diagnostics worsen:

| Walk diagnostic | Before | After |
| --- | ---: | ---: |
| Left-foot penetration maximum | 0 | 0.01132 |
| Right-foot penetration maximum | 0.05348 | 0.05558 |
| Leg-region edge stretch maximum | 4.431× | 3.544× |
| Torso edge stretch maximum | 2.789× | 2.324× |
| Head/neck edge stretch maximum | 1.858× | 1.992× |

The previous left boot floated above the assumed floor; exchanging clearance
for penetration is not a contact pass. Edge regions include shared seam edges;
these values diagnose the posed binding, not the cause of every mesh defect.

## What this establishes

There is a repeatable neutral-pose bias, and compensating it helps that pose.
Its transfer is pose dependent: a constant joint offset changes bone directions
differently as the body bends, and the decoder can amplify those direction errors
into large torso/neck/head rotations. This trial does not prove a particular
body-relative alternative will work, nor isolate foreground, features and learned
weights as the source of the pose dependence.

Subtraction preserves raw frame-to-frame joint differences to floating-point
precision; it does not freeze the predicted movement. It also cannot remove the
static output drift seen earlier. Preserving raw temporal differences does not
preserve decoded angular motion, because joint-to-rotation conversion is nonlinear.
Do not infer that the lower average head rotation relative to rest on the walk
is a measured improvement against unknown 3D source orientation.

Keep neutral calibration as a diagnostic/control. A further change needs to model
pose-dependent error or improve upstream inference, and must pass the reaching
and prone cases before another tumble. Do not promote this offset from a nicer
standing frame or smaller joint error alone.

## Stage decisions and evidence

| Stage | Decision | Reason |
| --- | --- | --- |
| Rig/source preparation | needs_review | Existing rig and sources reused; prior limitations remain |
| Neutral calibration | accepted for this control | Excluded static frames match known pose closely |
| Whole-body motion | rejected | Articulated rotation/mesh regressions and incorrect walk head motion |
| Contacts | rejected | Walk per-foot penetration worsens under the frozen floor assumption |
| Deformation | rejected | Reaching/prone fidelity and walk neck maximum regress |
| Ending / engine export | not_checked | Diagnostic NPZ/renders only; no new export or engine playback |

Reviewer: Codex, 2026-09-12. Visual review used original/alternate walk phases
0, 18, 36, 54 and known-pose comparison sheets (neutral frame 32, selected
articulated cases frame 8). Cases shown include a benefit (left step) and failures
(side forward reach, three-quarter prone reach). Selection is for review after
measurement, not further fitting. Full videos were decoded for integrity, not
continuously watched. Bone lengths, proper rotations, unchanged raw differences,
Blender/FK parity and frozen-input hashes were checked. No subframe, loop,
engine, dynamic generalization or default-promotion claim is made.

Outputs under [`experiments/out/salvage_reference_consistency`](../../experiments/out/salvage_reference_consistency):

- [Source / before / after walk](../../experiments/out/salvage_reference_consistency/comparison.mp4),
  [slow comparison](../../experiments/out/salvage_reference_consistency/comparison-slow.mp4),
  [alternate view](../../experiments/out/salvage_reference_consistency/other-view.mp4).
- [Known-pose comparisons](../../experiments/out/salvage_reference_consistency/controls-side.jpg),
  [alternate known-pose comparisons](../../experiments/out/salvage_reference_consistency/controls-orthogonal.jpg).
- Frozen protocol, offsets, baseline/corrected/truth motions, per-case and
  per-region metrics, independent audit, render audit, validation and hash-bound
  workflow review. No existing saved candidate was overwritten.

Reproduce with `.venv/bin/python experiments/salvage_reference_consistency.py`
in a fresh output folder; the script refuses to overwrite completed metrics.
Run `render_salvage_reference_consistency.py` with background Blender, then
`review_salvage_reference_consistency.py audit` and `package` with repo Python.
