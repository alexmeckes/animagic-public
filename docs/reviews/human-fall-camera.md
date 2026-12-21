# Human fall: one camera estimate across batches

The user approved this bounded follow-up to the
[fresh human-first fall](human-first-fall.md). The path remains novel-motion
video reconstruction for eventual Salvage adaptation.

## Frozen baseline and intervention

Baseline: `experiments/out/sam_body4d/human-fall/`. Candidate:
`experiments/out/sam_body4d/human-fall-camera/`. Both use the same source bytes,
144 frames at 24 FPS, person box, model configuration, seed 23 and batch size 32.
The baseline review and raw manifest hashes are recorded in the candidate's
`protocol.json`; no baseline outputs are overwritten.

The only inference intervention is to estimate camera intrinsics from the first
frame once and pass that matrix through every body batch. The camera estimate
and the frames receiving it are recorded. This implements the clip-wide camera
handling used by upstream's interactive entry point in our offline adapter.
It supplies an estimate, not exact camera calibration or measured gravity.
SAM3 and enabled Diffusion-VAS still run; actual completion calls are counted.
There is no target pose, root correction, smoothing, contact fitting or skin edit.

## Checks declared before inference

- Preserve all frames, finite raw body predictions and native playback timing.
- Verify supplied matrices and predicted focal remain constant across batches.
- Compare translation steps at frames 32, 64, 96 and 128 and throughout the clip.
- Diagnostic target: at least 70% reduction of the baseline's 0.529-unit frame-64
  camera translation jump, with no new larger jump elsewhere.
- Compare first-batch agreement, root-relative joint changes, projected-joint
  changes and source-mask equality; baseline agreement is not pose accuracy.
- Inspect source-facing and orthogonal views at the baseline's fixed framing.
  Keep the source visible at native timing, especially catch and landing.

One GPU session, maximum 30 minutes, with stop in the execution wrapper's final
cleanup. A numeric camera improvement alone cannot approve whole-body motion,
surface contacts, target transfer or export. No held-out generalization claim.

## Completed result

**Retain the explicit clip-camera option for this route; full motion remains
unqualified.** All 144 predictions are finite, all supplied matrices and predicted
focals are constant at 1312.804 pixels, and source masks are byte-identical to the
baseline. Source revision, configuration, seed, timing and subject setup match.
Five amodal calls completed; RGB completion was enabled but invoked zero times.
The A100 was stopped after a 569-second session including startup and retrieval.

| Camera-translation step, model units | Before | One camera |
| --- | ---: | ---: |
| Frame 32 / 1.33 s | 0.3573 | 0.0194 |
| Frame 64 / 2.67 s | 0.5293 | 0.0326 |
| Frame 96 / 4.00 s | 0.0529 | 0.0696 |
| Frame 128 / 5.33 s | 0.0024 | 0.0052 |
| Worst across all frames | 0.5293 | 0.0696 |

The targeted landing jump decreases 93.8%; the worst jump across the sequence
decreases 86.9%. The declared camera diagnostic target passes. Smaller later
transitions regress, particularly frame 96, which is now the worst. Constant
intrinsics do not eliminate temporal body/root estimation errors.

Root-relative joint-step p95 changes from 0.0615 to 0.0627 units; the maximum
changes from 0.1485 to 0.1472. This is not evidence of solved pose jitter.
The first batch agrees within 0.000031 camera units and 0.000489 joint-coordinate
units. Across the clip, median root-relative joint change is 0.0049 units, with
maximum 0.0719; median projected-joint change is 0.45 pixels, with maximum 16.93.
These changes measure intervention magnitude, not accuracy.

Thirteen phase/boundary samples have mean body-to-SAM silhouette IoU of 0.8644
before and 0.8649 after. Source-side outline agreement is effectively retained,
with small per-frame improvements and regressions. Projection conventions were
checked against saved projected joints. This uses inferred masks, includes
clothing/body mismatch and cannot establish hidden-limb depth or floor contacts.

## Visual review and delivery limits

Codex inspected the source-facing and orthogonal sequence sheet and full-size
matched frames 63, 64 and 96. The pronounced frame-63-to-64 position/scale jump
is reduced while the hand-catching posture is retained. Upright opening, forward
reach and prone ending remain recognizable. These are sampled-image judgments;
native 24 FPS before/after playback is supplied for user review, not claimed as
fully inspected real-time playback. No user acceptance is inferred.

The matched cameras use baseline framing without per-frame recentering. The raw
camera-space geometry is only converted for display; no world-gravity or ground
plane was recovered. Hand/foot contact, hidden limb orientation and smaller
temporal discontinuities remain to qualify before final Salvage delivery. No
Salvage transfer, SkinTokens, skin repairs, engine export or loop checks ran.
The saved inspection blend contains the final static pose, not an animation bake.

Stage decisions: technical checks accepted; camera intervention retained;
whole-body motion and contacts need review; target deformation/export not checked.
The hash-bound `workflow-review.json` records these separate decisions. The raw
baseline remains frozen and its earlier delivery rejection is not overridden.

Next evidence: localize the residual frame-96 root/pose discontinuity and review
support during catch/settling with an explicit camera-to-ground contract. Do not
perform another unchanged GPU rerun or promote this single case as generalization.
Exact-intrinsics known-pose calibration remains a separate deferred control.

## Reproduction

The candidate contains executed GPU scripts, configuration and resource receipts.
The adapter's new `--camera-mode clip` is explicit; historical batch behavior
remains the default for reproducibility. The session wrapper selects clip mode
for `human-fall-camera` and refuses to overwrite prior attempts.

```sh
.venv/bin/python experiments/execute_human_fall_sam.py --case human-fall-camera
.venv/bin/python experiments/measure_human_fall_sam.py --case human-fall-camera
/Applications/Blender.app/Contents/MacOS/Blender --background --python experiments/review_sam_body4d.py -- human-fall-camera --framing-case human-fall
.venv/bin/python experiments/compare_sam_body4d.py human-fall-camera
.venv/bin/python experiments/compare_human_fall_camera.py
```

Review artifacts are `output/comparison.mp4`, `output/before-after.mp4`,
`camera-comparison.json`, `measurements.json` and `workflow-review.json` beneath
`experiments/out/sam_body4d/human-fall-camera/`.
