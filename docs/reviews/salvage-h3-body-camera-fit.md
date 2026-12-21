# Salvage H3 body/camera alignment trial

**Decision: reject both candidates for animation delivery; retain the experiment.**
Reviewed by Codex on 2026-09-12. This is an agent assessment, not user acceptance.
Freeing body orientation improves source-only landmark agreement, but adding the
generated view still worsens that agreement. Neither candidate fixes the visible
head direction, and both increase hand-floor penetration.

## What was tested

Experimental video reconstruction on the existing Salvage character and goofy
one-shot fall. Reused the original video, saved curve-fit motion, SkinTokens rig
and padded H3 landing orbit. No new fal, SkinTokens or remote GPU inference.

The [previous trial](salvage-h3-region-fit.md) froze the body and inferred a camera
from its head. This test frees hip, waist, spine, clavicle, neck and head local
rotations, alongside an adjustable H3 camera. The original source camera stays
fixed to anchor global orientation. Root translations, leg local rotations and
skin weights stay fixed. Hip motion can still move the legs globally.

Two matched candidates use a smooth correction over frames 39–67, peaking at 53:

- Source-only: original-video head and foreground regions at frames 45 and 53,
  plus all original fit landmarks.
- Source + H3: identical constraints plus landing hand/head/foreground regions
  from the final H3 image, weighted 0.35.

Each fit runs 320 Adam steps: 160 for body/camera, then 160 also allowing arms and
adding hand-region objectives. Body rotation components are bounded to 0.45 rad,
arms to 0.6 rad. H3 camera rotation components are bounded to 0.35 rad, log scale
to 0.3, image offset to 80 pixels. These are component bounds, not total-angle
bounds. No parameter sweep or post-result motion repair was performed.

This tests a bundle of body freedom, region constraints and staged optimization;
comparison with the older arm-only fit cannot isolate each contribution. The
matched new pair isolates the effect of adding the H3 objective.

## Evidence and assumptions

Original source labels and color regions are image evidence. Skin-dominant
vertex regions, color-to-body correspondence, fixed source camera, nominal H3
camera, floor, smoothness and saved motion are assumptions or priors. The H3
image is generated evidence, not an independently observed pose. Rejected flow
tracks were not used as joint targets.

The symmetric projected-vertex/region distance does not model visibility or
exact textured surface correspondence. A head outline can match while its face
points the wrong way. The fitted camera is weak perspective and uncalibrated;
camera changes can absorb generated shape errors. Hidden shoulder/leg depth
remains unknown.

Before the real fit, one seeded synthetic control perturbed a known prone pose
and its novel camera. Average surface error fell from **0.037317 to 0.002313** rig
units; average joint error fell from **0.020849 to 0.003111**. This supports local
numerical recovery with consistent geometry. It does not validate H3 geometry,
global convergence, or independently accurate camera recovery.

## Results

Source errors use native 1280×720 pixel coordinates. Held-out labels are reused
development checks, not a fresh test set or 3D truth. Lower is better below.

| Metric | Curve baseline | Previous H3 arms | New source-only | New source + H3 |
| --- | ---: | ---: | ---: | ---: |
| Source fit mean, px | 13.31 | 14.08 | 12.54 | 13.09 |
| Source held-out mean, px | 44.16 | 45.69 | 42.73 | 44.27 |
| Frame 60 held-out arms mean, px | 46.49 | 55.47 | 38.11 | 49.47 |
| Maximum hand penetration, rig units | 0.00347 | 0.00178 | 0.01080 | 0.01058 |
| Maximum full-mesh penetration | 0.00879 | 0.00879 | 0.01080 | 0.01058 |
| Arm edge stretch p99 | 1.524 | 1.579 | 1.509 | 1.547 |
| Maximum hand vertex acceleration, rig units/s² | 26.10 | 28.13 | 25.58 | 23.21 |

The new H3 camera rotates **14.37°** from its initialization, with scale changing
from 625.77 to 658.54 pixels/rig unit. Its optimized hand/head projections look
closer to H3, but original-source held-out error is 3.6% worse than the matched
source-only fit; frame-60 arm error is 29.8% worse. H3 is slightly worse than the
curve baseline on overall held-out error, despite improving over the previous
H3 arm-only trial.

The new source-only fit improves frame-60 arm error by 18.0% over the curve
baseline, but its penetration regression prevents promotion. The averaged
sampled floor penalty did not control worst-case full-mesh hand penetration.

## Visual and technical review

Inspected source skeleton overlays at frames 45, 53 and 60; original-camera mesh
comparisons at 45, 53, 60 and 68; alternate-camera meshes at 53 and 60; and head/
hand projection overlays. The face still points toward the viewer and upward
at landing instead of following the source's bowed direction. The alternate
view exposes different arm orientations, without independently validating them.
There is no convincing whole-action fix. No skin repairs were made.

Both candidates preserve inactive local rotations and root translation exactly;
all positions outside the correction window are unchanged. Rotation determinants
pass numerical checks. Blender bone positions agree with the saved FK result to
at most 1.31e-7 rig units. Both views render every changed frame; unchanged frames
reuse the exact baseline render. Full-resolution mesh deformation was measured.

Normal and slow review videos were generated and fully decoded for integrity.
Visual assessment used sampled frames, not continuous playback or engine review.
There is no delivered animation export, reimport check or new skin qualification.

## Artifacts and next experiment

All outputs are under
[`experiments/out/salvage_h3_body_camera_fit`](../../experiments/out/salvage_h3_body_camera_fit):

- [Mesh comparison](../../experiments/out/salvage_h3_body_camera_fit/comparison.mp4)
  and [slow comparison](../../experiments/out/salvage_h3_body_camera_fit/comparison-slow.mp4).
- [Alternate view](../../experiments/out/salvage_h3_body_camera_fit/other-view.mp4),
  [skeleton overlay](../../experiments/out/salvage_h3_body_camera_fit/skeleton-phases.jpg),
  [projection overlay](../../experiments/out/salvage_h3_body_camera_fit/projection-overlay.jpg).
- `protocol.json`, input hashes, candidate NPZs, camera estimates, optimization
  logs, controls, full mesh caches, metrics, render audit and `review-hashes.json`.

The next useful evidence test is to recover **head/torso facing**, using verified
asymmetric features such as visible nose/ear/shoulder surface correspondences,
with visibility handled explicitly. Start with known rendered truth, then mark
uncertain or occluded real features as unknown. First prove this distinguishes
the correct facing from the current wrong pose. Separately use per-hand contact
constraints and full-mesh extrema for floor validation. Another unconstrained
GPU run or a better H3 region score alone would not address these failures.
