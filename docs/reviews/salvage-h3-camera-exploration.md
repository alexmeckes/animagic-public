# Salvage H3: simpler arcs and a level source camera

**2026-09-12 — retain the level-camera variants for further exploration.**
They visibly improve on the [first orbit](salvage-h3-camera-control.md), while
exact hidden geometry and calibrated camera observations remain unqualified.
The [actual-fall keyframe follow-up](salvage-h3-fall-keyframes.md) retains useful
arm views while exposing a landing-hand framing failure.
Codex reviewed sampled start, middle, end-of-arc and final-hold comparisons.
No continuous playback or user acceptance is claimed.

## Controlled changes

The user authorized continued exploration. Three additional 5-second fal H3
camera-control requests ran, inspected sequentially. They support the existing
Salvage **video-driven fall reconstruction** work; this remains a frozen-pose
observation experiment, not a new animation or recovered fall.

All use the same saved conditioned SkinTokens rig, exact `left_step` pose,
original materials, lighting, seed 19, 768P and balanced prompt expansion.
No new rigging, motion inference, tracking, fitting or skin repair ran.

1. **high45:** same elevated source image as before; a single 0→45° arc reaching
   its endpoint at normalized time 0.7, then holding. The shorter prompt describes
   a motionless rigid sculpture in a white void, with no anatomical side labels.
   This changes prompt and trajectory together; neither is isolated against the
   original orbit.
2. **level45:** same request settings as high45, changing only the source image's
   camera to zero elevation. Blender preserves the look-at point, radial
   distance, lens, shifts and exact posed mesh. Bone-head placement error remains
   6.996e-8 rig units. The API's image-dependent expanded prompt also changes, so
   this is a test of the complete input-camera intervention, not a proof of the
   model's internal coordinate system.
3. **level90:** same level input and prompt, with the arc extended to 90° after
   inspecting the improvement at 45°. This reveals the character's rear side.

The [official API](https://fal.ai/models/minimax/h3-max/camera-controls/api)
documents normalized keyframe times and balanced/quality prompt expansion, but
does not clearly document a disable switch for this endpoint. No unsupported
flag was guessed. All three saved expanded prompts preserve the rigid/frozen
instruction and omit the earlier left/right-leg relabeling.

## Results

Artifacts live under `experiments/out/h3_camera_explore/`, with separate immutable
inputs, request IDs, raw results, comparisons and hash manifests per variant.

| Variant | Median silhouette IoU at requested yaw | Final silhouette IoU | Hold minimum IoU to first sampled hold frame | Provider inference |
| --- | ---: | ---: | ---: | ---: |
| high45 | 0.730 | 0.692 | 0.956 | 3.303 s |
| level45 | 0.917 | 0.902 | 0.894 | 3.053 s |
| level90 | 0.854 | 0.854 | 0.950 | 3.384 s |

These are descriptive **2D silhouette overlaps**, not percentages of correct
animation or 3D anatomy. The foreground method is the same as the first control:
threshold, largest component, filled contour, isotropic height normalization and
centering. Requested yaw is sampled from an exact 15° Blender bank. Camera
intrinsics/extrinsics are not recovered; roll, elevation, shape and pose can all
affect the scores. Normalization hides framing/scale drift. There is no numerical
pass threshold, and 45°/90° arcs do not expose the same amount of hidden geometry.

The high45 result retains a white background but visibly tilts relative to the
known render. Both level variants stay much more upright. The level90 result
reaches a recognizable rear view and preserves the broad raised-leg versus
standing-leg arrangement. Exact arm spacing, overall/body shape and boot shape
still differ from the known render. The level45 final hold drifts more than
high45 by the normalized silhouette check; keep that regression visible despite
the improved overall view match.

Observed: closer silhouettes, reduced apparent tilt, clean white scene,
recognizable rear view and broad leg arrangement. Inferred: level source-camera
conditioning helps this model maintain the desired orbit. Unknown: the internal
camera convention, exact generated limb geometry, temporal consistency across
independently generated pose images, and transfer to the actual fall.

## Review decisions and provenance

Reviewer: Codex, agent, 2026-09-12. Reviewed `comparison-sheet.jpg` and the expanded
prompt for each variant. Comparisons preserve the generated frames against
known requested yaw; their exact hashes are in each `review-hashes.json`.

| Variant | Request ID | Raw generated MP4 SHA256 |
| --- | --- | --- |
| high45 | `01a09662-62d3-79d3-826d-036b7bf293f3` | See `high45/review-hashes.json` |
| level45 | `01a09663-eb38-7a50-90d4-a76f5eeda63b` | See `level45/review-hashes.json` |
| level90 | `01a09664-c202-72d2-9adf-89750e0b15d2` | See `level90/review-hashes.json` |

- **Technical:** all three requests completed; videos decoded and comparisons
  generated. Reported inference is backend denoising time, not end-to-end latency.
- **Exploration outcome:** retain level45 and level90; high45 retains the tilt
  failure as evidence. This does not invalidate the original orbit's rejection.
- **Source/visibility stage for reconstruction:** `needs_review` for level
  variants; hidden geometry and camera calibration remain unresolved. high45 is
  `rejected` for the intended world-up orbit because visible tilt persists.
- **Rig, recovered skeleton, surface contacts, deformation, animation ending,
  export and engine:** `not_checked` in this experiment. A camera hold is not an
  animation ending. No animation delivery or pipeline-default promotion.

## Workflow implication and next useful test

For source-video generation, a level reference camera and a simple short arc are
promising preparation choices. This does **not** mean an existing elevated video
can be made level by a 2D image rotation: changing viewpoint requires geometry.
Nor does the test explain every prior pipeline failure.

Keep the known-pose control and test selected real fall keyframes next, separating
camera agreement, action/side identity and generated pose plausibility. Until
those are checked, generated angles can only propose hypotheses for hidden poses;
they cannot be inserted as calibrated measurements. Multiple static orbits also
do not automatically form synchronized views of an animation.

Local review can be rebuilt without another paid request:

```sh
.venv/bin/python experiments/review_h3_explore.py level45
.venv/bin/python experiments/review_h3_explore.py level90
```

`h3_camera_explore.py collect <variant>` recovers each saved request. Submission
guards prevent duplicate calls. Inputs are frozen in each `protocol.json`;
changing those bytes invalidates the associated review.
