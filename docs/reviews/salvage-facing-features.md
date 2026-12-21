# Salvage head-facing feature test

**Decision: reject for animation delivery.** Reviewed by Codex on 2026-09-12;
agent assessment, not user acceptance. Identified features fit much better in
2D, but the head still faces too far toward the viewer, and held-out head
alignment regresses. Body and hand mesh remain exactly unchanged.

## Scope and evidence

Experimental video reconstruction of the same Salvage one-shot fall, using the
saved SkinTokens character, original AI video and frozen curve-fit baseline.
Local CPU fitting and Blender renders only; no new fal or GPU inference.

The previous landing annotations had a crown target but no nose target at frame
53. Source inspection found visible nose and cap-front profiles at frames 45,
49, 53, 57 and 64. Ears, hidden eyes and exact shoulder surface correspondences
were not reliable enough to add. These are manually checked approximate image
features with 12-pixel uncertainty, not automatic detections or verified joint
centers. Their correspondence to specific surface vertices remains approximate
because the generated source can change shape and profile extrema can move
across the surface.

Only Head local rotation changes. The camera, head joint position, neck, body,
arms, legs, root translations and skin weights stay fixed. A bounded rotvec
correction uses smoothstep interpolation at knots 38, 45, 49, 53, 57, 64, 68,
with zero corrections at the endpoints. Rotation components are bounded to
1.6 radians. The first 300-step fit aligns the head region; the next 300 steps
refine that result with nose and cap-front targets, weighted 3. This isolates
head rotation, but cannot correct a misplaced head joint or wrong neck/body
pose. There is no skin-strain optimization or contact repair.

## Problems caught during the test

1. The original averaged nose proxy lies inside the mesh. It was replaced with
   the actual nose-tip surface vertex 5659. Visibility checks rejected the
   prone and forward-reaching synthetic controls; the neutral control exposes
   both selected features. These rejected preparations are retained.
2. A feature fit from the wrong initialization reached a 2D match while its
   known head orientation remained 22.76° wrong. This used the preliminary brow
   proxy and is not a result for the final cap-front correspondence. A staged
   outline-first initialization was tested and retained explicitly, rather than
   hiding that failure.
3. Enlarged mesh inspection showed the preliminary “cap” vertex 5812 was on the
   brow. This was an implementation error. The final cap-front vertex is 5833;
   the earlier run and solver are archived under
   `experiments/out/salvage_facing_features_brow_proxy`. That run is invalid as
   a cap-correspondence experiment. The final experiment was rerun with the
   corrected mapping and a new input-hash protocol.

Final known-neutral control head error is **0.056°** after outline fitting and
**0.036°** after feature refinement. Both surface features pass the synthetic
depth/triangle visibility check, and rendered control poses agree visually.
This is a local known-pose sanity check, not proof of global uniqueness or
generalization to the fall. The earlier failures are not counted as successes.

## Final results

Pixel errors use native 1280×720 source coordinates. Original held-out labels
are reused development checks, not fresh validation or 3D truth. Their original
nose measurement still uses the old surface-average convention for consistent
baseline comparisons; the new feature-fit metric uses the corrected tip.

| Metric | Frozen baseline | Outline only | Then identified features |
| --- | ---: | ---: | ---: |
| New feature fit mean, px | 65.43 | 56.49 | 5.83 |
| Original source fit mean, px | 13.31 | 13.69 | 14.24 |
| Original held-out mean, px | 44.16 | 44.40 | 44.78 |
| Frame 60 crown error, px | 66.55 | 69.78 | 87.25 |
| Frame 60 nose error, px | 36.84 | 43.55 | 41.54 |
| Maximum hand penetration, rig units | 0.00347 | 0.00347 | 0.00347 |
| Maximum full-mesh penetration | 0.00879 | 0.00879 | 0.00879 |
| Head-region edge stretch p99 | 1.480 | 1.484 | 1.493 |
| Head-region edge stretch max | 2.391 | 2.497 | 2.394 |
| Head vertex acceleration max, rig units/s² | 21.79 | 26.54 | 24.56 |

At landing the feature fit turns/tilts the head somewhat, but the face remains
much more visible than in the source. At frames 60 and 64 the head still lifts
incorrectly. The alternate render confirms different orientation, not a
convincing fix. All final fitted features pass the mesh visibility check at
the five observation frames; visibility alone does not establish correct pose.

This trial supports a narrower conclusion: two identified points can align
closely while whole-head orientation and silhouette remain wrong. Fixed head
position, source/mesh shape differences, approximate correspondences, temporal
interpolation and orientation ambiguity remain possible contributors. It does
not identify a unique cause, nor show that another GPU run would solve it.

## Verification and artifacts

All non-head local rotations, all joint positions, hand vertices and vertices
with zero Head weight remain unchanged to numerical precision. Mesh frames
outside 39–67 are identical to baseline. Rotations pass determinant checks;
Blender joint positions agree with saved FK within 8.2e-8 rig units. No body
skeleton or skin changes were made. Both-view mesh and known-control renders
were inspected at sampled frames. Review videos were fully decoded for
integrity; no continuous visual playback, export/reimport or engine review is
claimed. This is not an automated feature detector or a qualified animation.

Outputs and exact review bindings are under
[`experiments/out/salvage_facing_features`](../../experiments/out/salvage_facing_features):

- [Mesh comparison](../../experiments/out/salvage_facing_features/comparison.mp4),
  [slow comparison](../../experiments/out/salvage_facing_features/comparison-slow.mp4),
  [alternate view](../../experiments/out/salvage_facing_features/other-view.mp4).
- [Feature overlay](../../experiments/out/salvage_facing_features/feature-overlay.jpg),
  [known controls](../../experiments/out/salvage_facing_features/control-renders.jpg),
  `feature-mesh-audit.png`, source images, protocol, observations, NPZ candidates,
  full mesh caches, metrics, render audit, validation and `review-hashes.json`.

The next evidence test should distinguish competing orientations with richer
visible face/cap structure and temporal evidence, including frames where eyes
are visible. Compare whole-head rendering and allow unknown observations;
do not infer success from a low two-point error. Verify feature identity on an
enlarged textured mesh before spending a fit on it. Keep this unsuccessful case
as a regression, with the body/hand preservation checks intact.
