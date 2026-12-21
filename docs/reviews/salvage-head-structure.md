# Salvage head structure and temporal orientation test

**Decision: retain as an experimental facing estimate; reject for animation
delivery.** Codex review, 2026-09-12; not user acceptance. The landing head now
bows forward in the sampled mesh renders, which is closer to the source's
facing than the sideways alternatives. Its image placement worsens, so this
does not solve the animation or establish the true 3D head orientation.

## Test and provenance

Experimental video reconstruction of the same Salvage one-shot fall. Reused
the original source video, SkinTokens GLB/weights and frozen curve-fit motion.
No new fal, SkinTokens or remote GPU inference. This is a local CPU evidence
test on saved motion, followed by Blender diagnostic renders; it is not yet
an integrated upstream orientation estimator or an automatic detector.

The [two-feature trial](salvage-facing-features.md) showed that a low point error
could retain incorrect facing. This test compares **rendered head structure**
and uses **global head orientation across frames**, while keeping the source
camera, neck, body, arms, legs, root and all joint positions fixed.

The implementation has three parts:

- A CPU triangle rasterizer with perspective-correct depth and full-character
  occlusion. Head triangles come from skin regions; approximate cap and white
  eye triangles come from the original texture atlas plus anatomical bounds.
  Original vertex/triangle correspondence is verified before classification.
- A fixed bank of 420 absolute head orientations: seven pitch values, five
  roll values, twelve headings. Each rendered head is centered and scaled to
  a 128×128 image with aspect preserved. This separates orientation evidence
  from image placement and scale; raw-coordinate checks remain independent.
- Dynamic programming chooses a sequence across frames 45, 49, 53, 57, 64,
  balancing image evidence with a fixed geodesic smoothness prior. Original
  orientations at 38 and 68 anchor the ends; smoothstep/Slerp interpolation
  fills the interval. Head local rotations are then derived from the chosen
  global rotations and unchanged neck transform.

Two candidates share the same bank, timing, anchors and temporal prior:
`silhouette` uses only the head outline; `structure` also uses reliable cap/eye
regions. This comparison isolates the added regional evidence within the new
retrieval method. Comparing against the old point fit changes several factors
and cannot isolate each one's contribution.

## Evidence, priors and unknowns

The source head silhouette is available at all five fitting frames. Cap/face
divisions are approximate agent interpretations at frames 45 and 64, using
horizontal seams at native y=278 and y=343 with a 20-pixel uncertainty band.
Only frame 64 contributes a bounded white-eye region. Cap/face interiors and
eyes at other frames remain unknown; they are not labeled as absent.

The source tracking texture obscures structure and its generated appearance
can drift. Atlas color thresholds are approximate semantic regions, not
validated anatomical segmentation. Canonical normalization deliberately discards
placement/scale evidence. The assumed source camera, rig proportions, coarse
orientation bank, fixed head pivot, temporal prior and endpoints can bias the
result. Unseen anatomy and actual 3D head orientation remain unknown.

## Controls and implementation validation

Three off-grid known mesh orientations were recovered from their rendered
masks before the actual fall test:

| Known Euler xyz, degrees | Silhouette angular error | Structure angular error |
| --- | ---: | ---: |
| 20, 10, −25 | 36.52° | 27.89° |
| 65, −10, 35 | 9.26° | 9.26° |
| −35, 20, 70 | 13.41° | 13.41° |

The preset median criterion passes at 13.41° for both methods. The worst case
improves, but still has substantial error. These shared-renderer controls test
retrieval, not real-video geometry or broad generalization. They do not support
a claim of precise head-pose recovery.

An independent Blender emission render checks triangle labeling and projection
on the initial pose and candidate landing. Face/cap mask IoUs are 0.965–0.975.
Eye coverage is insufficient for a strong parity claim: absent in both initial
masks and only two versus three pixels at landing (IoU 0.667). A separate
overlapping-triangle test verifies that the nearer triangle wins in either
draw order. Semantic raster validation is separate from source-label accuracy.

## Results

The normalized structural cost below evaluates every candidate with the same
regional objective. It is a fitting score, not independent accuracy.

| Metric | Curve baseline | Previous two features | New silhouette | New structure |
| --- | ---: | ---: | ---: | ---: |
| Mean normalized structural cost | 0.2744 | 0.2485 | 0.1839 | 0.1600 |
| Original held-out landmark mean, px | 44.16 | 44.78 | 46.90 | 49.37 |
| Frame 60 crown error, px | 66.55 | 87.25 | — | 184.06 |
| Frame 60 nose error, px | 36.84 | 41.54 | — | 132.95 |

Normalized structure mismatch falls 35.6% versus the previous feature fit and
13.0% versus the matched silhouette method. Original held-out landmark error
worsens 11.8% versus the curve baseline. Held-out labels are reused development
checks at 8, 38, 60 and 105, excluded from selection; they are not fresh 3D truth.

The silhouette candidate selects a sideways tilt at landing. Added cap/face
evidence instead selects approximately 60° forward pitch, −15° roll and 30°
heading at frames 53 and 57. Sampled original and alternate mesh renders show
a bowed head rather than a face turned up toward the viewer. The source head
is still positioned differently: head bounding-box center error grows from
3.8 to 48.1 pixels at frame 53, and from 66.0 to 116.3 pixels at frame 60.
Because only orientation changes, normalization can improve shape while
rotation around the fixed pivot shifts the visible head away from its source
location. This exposes a conflict; it does not prove the neck or camera is the
sole cause.

Body/arm/hand vertices and all joint positions remain exactly unchanged.
Maximum hand penetration stays 0.00347 rig units; full-mesh penetration stays
0.00879. Head edge stretch p99 decreases from 1.480 to 1.322, while maximum head
vertex acceleration increases from 21.79 to 32.00 rig units/s². These are mixed
deformation/temporal results, not a skin-quality approval.

## Review, artifacts and next step

Reviewed sampled source/mesh phases at 45, 53, 60 and 64, alternate mesh views,
normalized region comparisons, and independent semantic raster images. Original
body skeleton transforms are unchanged; both Blender views agree with saved FK
within 8.2e-8 rig units. Frames outside 39–67 are unchanged. Normal and slow
videos are fully decoded for integrity; continuous visual playback, export,
reimport and target-engine review were not performed. No defaults are promoted.

Artifacts under
[`experiments/out/salvage_head_structure`](../../experiments/out/salvage_head_structure):

- [Character comparison](../../experiments/out/salvage_head_structure/comparison.mp4),
  [slow comparison](../../experiments/out/salvage_head_structure/comparison-slow.mp4),
  [alternate view](../../experiments/out/salvage_head_structure/other-view.mp4).
- [Region comparison](../../experiments/out/salvage_head_structure/structure-comparison.png),
  source masks, known controls, orientation banks, selections, candidate NPZs,
  mesh caches, metrics, placement diagnostics, renderer audits and validation.
- `protocol.json` records the frozen setup and input hashes;
  `review-hashes.json` binds the exact reviewed inputs, outputs and report.

The next bounded test should preserve this facing estimate as an uncertain
constraint while fitting head/neck placement against the original image.
Evaluate orientation and raw placement together, with fixed body/hand regression
checks. A candidate must pass both; neither a low point error nor a good
normalized silhouette is sufficient alone. Retain the worse placement and
control outlier as regression evidence before adding this method to the GPU
workflow.
