# Salvage walk: visible-hand and local-surface contact test

**Result: fewer intersections, but rejected as an animation repair.** The near
hand becomes visible in all64frames, but the source match regresses and actual
crossings remain. The rendered arm swings too far backward during part of the
walk. Do not promote this candidate or call the prior clipping motion acceptable.

Active target: same Salvage deckhand AI walk, video-reconstruction path. Existing
SkinTokens rig and crotch weight patch remain frozen. This trial ran one local
CPUfit and Blender diagnostic renders; no GPU/fal/video/skinning run. Rig-space
Z-up,Xlateral,−Yforward;64keys at12.8FPS, original120frame24FPSsource and selected
source indices retained. Head,torso,pelvis,legs,feet and shoulder anchors fixed.
No loop,ending,animated export or engine qualification.

Baseline is `experiments/out/salvage_walk_reattach_arms/candidate.npz`; rig remains
`experiments/out/salvage_walk_crotch_fit/rig_data.npz` / `rigged.glb`. Candidate and
review artifacts are in `experiments/out/salvage_walk_visible_contact/`.
`protocol.json` freezes input hashes and budget; `review-hashes.json` binds the
motion, reports, scripts and review media. Reviewer: Codex agent,2026-09-13.
User-reported intersection remains controlling feedback; no user acceptance.

## Diagnostic and hypothesis

A full-scene depth rasterizer measures the **visible** hand surface centroid.
The body's label is zero but it still writes depth and occludes hands. Two of
three face vertices must be hand-dominant to label a hand triangle. This is an
inferred surface region, not perfect semantic correspondence. The existing
compiled rasterizer is reused; an independent synthetic control checks an opaque
body hiding a hand, order invariance, and a visible hand in front.

On the baseline, visible versus full-hand projected centers differ by about10px
near and11px far. Near hand visibility is missing in9/64frames, despite a source
observation in each. This exposes a defect hidden by a good whole-center score,
but the offset is too small by itself to explain all the clearance/fidelity
conflict. Far hand is visible on all15observed baseline frames.

One500-step float64 CPU Adam fit with17cubic spline controls per arm degree of
freedom, lr.02, initialized from the prior arm fit. Three changes form one bundle:

- Visible-minus-full centroid offsets, refreshed every20steps with stopped
  gradients through raster visibility. Invisible observations use the full center
  as a recovery guide; missing visibility remains a reported failure.
- Closest points among32nearest body-triangle centroids and outward normals,
  refreshed every20steps. A local signed-plane surrogate with.003margin replaces
  the convex hull. Body geometry is frozen at the baseline. This approximation
  is independently checked using actual posed triangle intersections.
- Up to±45°globalZarm-plane yaw in addition to existing swing,abduction,elbow flex.
  Head and nonarm transforms remain fixed. Straight-walk relaxed-arm,opposite
  swing and smoothness priors remain inferred, not source3Dtruth.

Observed coordinates and frame%4==2 exclusions are unchanged. Source hand identity,
visibility masks,body-region identity,camera/depth and true joint rotations remain
uncertain. This bundled test cannot attribute changes to any one component.
No parameter sweep or second fit was run.

## Results and regressions

Actual nonadjacent forearm/hand/body triangle crossings were audited at253times
using local quaternion SLERP,linear root and FK, with the same frozen face coverage
as the earlier intersection audit. Shared/coincident vertex attachments are
excluded; upperarm crossings are separately reported, not silently discarded.

| Measurement | Baseline | Candidate |
| --- | ---: | ---: |
| Near distal triangle-pair samples |25211|960|
| Near samples with distal crossing |212/253|58/253|
| Far distal triangle-pair samples |20659|2166|
| Far samples with distal crossing |253/253|126/253|
| Near missing visible hand at keys |9/64|0/64|
| Near excluded visible error, common15observations |13.67px|37.80px|
| Far excluded visible error, common3observations |43.47px|65.33px|
| Full mesh edge stretch maximum |2.618×|2.641×|
| Full mesh edge compression minimum ratio |.0263×|.0723×|

The96%near/90%far reduction describes crossing triangle-pair samples, not percent
penetration depth or visible quality. New far-hand visibility disappears on one
of the four excluded observations; it is not counted as a zero-error match.
Common-visibility comparisons above avoid comparing different available subsets.
Source whole-center metrics are saved separately. New near whole-center excluded
error is44.67px(previous7.02); far70.08px(previous41.89).

Upperarm crossing pair samples also decrease10108→5246near and13273→7597far, but
remain. Neither whole-body clearance nor shoulder deformation is qualified.
Head and boot mesh are exactly unchanged across253samples. Foot minima remain
−.0002627/−.0002727rig units; existing contact/belt limitations remain inherited.

## Review and delivery

Blender imports the unchanged patched GLB and renders64keys in the same source and
alternate cameras. Pose-head parity is checked; baseline PNGs are reused with byte
identity verification. Agent reviewed source/before/after and alternate-view phase
sheets: the near hand is no longer swallowed by the overalls at the start, but a
large backward arm excursion around2.8seconds deviates visibly from the source.
This is sampled visual review, not observed continuous playback. Normal and
half-speed videos are decoded for64frames at12.8/6.4FPS.

- Source/visibility: needs_review; improved coverage does not resolve identity or depth.
- Whole-body motion: rejected for delivery; arm excursion/source placement regression.
- Contacts: rejected; actual forearm/body crossings remain on both sides.
- Preservation: passed for protected head/boot surfaces and nonarm skeleton.
- Skin/deformation: needs_review; frozen rig, no new binding or challenge qualification.
- Loop/ending/export/engine/generalization: not_checked; no default promotion.

Artifacts include `metrics.json`, `common-visibility.json`, `raster-control.json`,
`subframe-preservation.json`, `triangle-audit.json`, `comparison.mp4`,
`other-view.mp4` and half-speed versions. The baseline visibility diagnostic is
`experiments/out/salvage_walk_visibility/baseline.json`.

Next useful evidence is a known, collision-free arm trajectory rendered on this
same character and camera, with exact visible masks and known3Dmotion. Test this
objective from an incorrect initialization against that control before another
AI-video fit. Existing whole-body neutral controls do not validate this arm/contact
objective. This would separate solver/constraint failure from source ambiguity;
more loss tuning on this rejected clip would not establish that distinction.
