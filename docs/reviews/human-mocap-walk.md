# Human-first MoCapAnything V2 walk retest

**2026-09-15: retain as a promising diagnostic route, not a replacement for SAM.**
The same public MoCapAnything checkpoint now recovers a recognizable human walk
when conditioned on independent human rest anatomy. Raw positions and learned
rotation FK retain alternating legs, low arms and an upright torso in inspected
views. Frozen motion transfers onto the original Salvage skin, but feet and head
orientation remain unqualified. No smoothing or pose repair was used to obtain
this result.

## Intent and provenance

- Path: novel-motion video reconstruction, independent human recovery, then
  explicit target-proportion transfer. This is not donor-animation retargeting.
- Source: the already-reviewed `sam_body4d/human-suite-walk/input.mp4`, SHA-256
  `33c80ac9c7a2c337673d8c9fdc0b028c001fd5d2ab95fa5450e0405d8aa74582`.
  All 145 frames at 24 FPS were retained; final pose is at 6.0 seconds and the
  video container holds 6.0417 seconds including the last frame's exposure.
- Reference: local Three.js/Mixamo Soldier GLB, **rest only**, its original
  49-joint hierarchy, and a matching three-quarter transparent rest render.
  All object animation data was cleared before extraction. The reference is a
  normally proportioned armored human, not the source person's exact anatomy.
- MoCapAnything source commit `c99fb22c2f6001958c73c197065322b98ca0b93b`, model
  revision `4b8c28e69aea9e39610264818d83153d59219bd6`: unchanged from prior trials.
- Local Apple MPS float32 DINOv2, T5 and MoCapAnything; Blender reference/rendering;
  Godot export-fidelity checks. No new cloud GPU, fal video, SAM recovery or
  SkinTokens run. Existing SAM2 object masks are shared 2D observations, not SAM
  pose conditioning. SAM 3D predictions are read only by the comparison script.
- Output: `experiments/out/human_mocap_walk/`. `protocol.json` freezes the model,
  inputs, script hashes, hypothesis and budget before motion inference.

## Controlled trial

One 145-frame video prediction plus one 16-frame exact-reference control, with
one rest pose/rotation memory entry and the corrected parent-local-offset adapter.
Native timing, full-precision image features and strict checkpoint loading are
retained. No calibration-memory sweep, source regeneration or parameter search.

This changes source appearance, action, reference anatomy/names/appearance,
segmentation and sampling relative to the old stylized-character fall. It tests
the new practical workflow; it cannot isolate proportions as the cause. The
previous reference-view and 17-entry memory failures remain valid evidence.

Preprocessing review caught palette-indexed SAM2 masks incorrectly converted to
palette luminance. Those washed-out crops/features are preserved in
`rejected-mask-preflight/`; **no motion inference used them**. The accepted path
converts object ID 1 to opaque foreground and 0 to background. Source crops and
the reference were visually checked before the learned motion run.

## Raw recovery evidence

| Diagnostic | Result | Interpretation |
| --- | ---: | --- |
| Full walk inference / neutral control | 2.79 s / 0.30 s | Local model execution after loading, not end-to-end latency |
| T5 + DINO feature stage | 9.94 s | Includes this stage's model loading; excludes preparation/review |
| Main limb raw length error | median 4.68%, p95 17.54% | Still not exact supplied-skeleton geometry |
| All-joint length error | median 16.75%, p95 128.25% | Short/finger segments remain problematic; body-only metrics cannot hide them |
| Torso tilt from assumed camera-up | median 4.95° joints / 4.92° FK | Upright in this source; gravity is not calibrated |
| Limb direction disagreement with SAM | median 8.19° joints / 9.08° FK | Agreement of two estimates, not measured accuracy |
| Neutral body error | 3.56% height joints / 4.49% FK | Known reference is not reproduced exactly |

`metrics.json` retains worst cases, all-joint results, frame-step diagnostics and
per-limb SAM differences. Both methods are displayed in original camera axes,
root centered, with one fixed body-height normalization each. There is no
per-frame orientation fit, time warp or alignment to SAM. Orthogonal views are
views of the same inferred body, not extra observations.

Agent inspection of native frames 0, 72, 96 and 120 in source/orthogonal views
permits a diagnostic transfer: the broad action is present, arms are low and legs
alternate. Opening knees bend more than the source, and ankle-to-toe segments
slope downward. Exact far-side motion and support remain unknown. Normal- and
half-speed videos are generated; this record does not claim human continuous
playback approval.

## Frozen transfer and mesh comparison

The common SAM geometric adapter transfers two fixed MoCap position sequences:
raw predicted joints, and positions reconstructed from learned rotations. **The
second branch does not transfer every learned rotation/twist directly**; both
branches preserve directions while enforcing target lengths. Head orientation
uses the learned head frame and its declared rest-axis mapping.

MoCap toe-base substitutes for SAM toe-tip averages and its head pivot substitutes
for SAM ear midpoint. These are anatomical correspondence differences, so bad
boot pitch cannot be attributed solely to model inference. Root horizontal
removal and unilateral actual-skin floor lift are shared game/display conventions.
No forearm stabilization, cycle selection, smoothing, contact IK or skin edits
run. The comparator uses the existing **raw** SAM transfer, not the endorsed
smoothed game cycle.

The original skinned Salvage character was rendered at all 145 native frames
from two shared orthographic views. The previews retain recognizable walking,
but MoCap boots tilt and the head faces differently from the SAM/source result.
The joint branch needs up to 0.0231 target units of floor lift, with a largest
frame-to-frame lift change of 0.0165. The FK-position branch needs 0.00818 maximum
lift and 0.00671 largest lift change. These adjustments are not contact recovery.

The joint-driven diagnostic GLB was imported into Godot and sampled at 48 FPS.
All 145 native keys match the expected skinned surface: maximum surface error
`3.92e-5` target units; rest correspondence error `6.71e-8`. This qualifies export
fidelity only. It is a full clip, not a seam-closed game walk cycle.

## Review decisions and next evidence

| Stage | Decision |
| --- | --- |
| Reference/crop/tensor correspondence | Accepted for bounded diagnostic |
| Source action | Reuse prior diagnostic source review |
| Broad human action | Accepted for diagnostic transfer, not production |
| Feet, head, fingers and hidden-side accuracy | Needs review / unresolved |
| Actual target skin preview | Produced and sampled in two views; no deformation acceptance |
| Native-key Godot roundtrip | Accepted technically |
| Contact/collision quality, loop seam, smooth engine playback | Not accepted / not qualified by this trial |
| Default promotion or cross-character generalization | Not established |

**Next useful experiment:** test the human-to-target foot and head correspondence
on known poses before adding smoothing or rerunning inference. Preserve the same
source, reference, checkpoint and predictions. Calibrate ankle/toe surface frames
and neutral head facing, then evaluate on held-out poses so this does not become
a walk-specific posture patch. Keep SAM as the endorsed route in the meantime.

Artifacts: `mesh-comparison.mp4/.gif` (labeled target meshes), `comparison.mp4`
and `comparison-slow.mp4` (raw recovery), `salvage/salvage-mocap-human-walk.blend`
and `.glb` (diagnostic joint-driven full clip), `workflow-review.json` (hash-bound
agent decision), and `salvage/engine-roundtrip.json` (Godot numeric check).

Reproduction uses `render_human_mocap_reference.py`, then `human_mocap_walk.py`
prepare/features/predict, `review_human_mocap_walk.py`,
`transfer_human_mocap_walk.py`, `render_human_mocap_transfer.py`, and
`package_human_mocap_walk.py`. The model stages use the existing isolated
MoCapAnything environment. Fresh identities are required for another trial;
do not overwrite the frozen predictions or bypass the human-review gate.
