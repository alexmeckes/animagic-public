# Salvage roll: local clip-level position trial

The user authorized testing a position solver on saved SAM output. Keep every
articulated MHR array fixed and preserve the original roll, rejected short filter
and previous Salvage fall. No GPU or source generation.

One bounded hypothesis combines preserved SAM image projections, inferred mat
support and temporal root regularity. The mat plane comes from four source-image
corners and an assumed planar parallel-edged rectangle; its offset is registered
to the original opening body. The lowest fixed body surface supplies a soft
continuous-contact constraint, allowing the supporting region to change during
the roll. This is a prior, not independently measured contact. Stationary foot
centroids are constrained only during reviewed initial/final holds.

SAM projected landmarks are explicitly a preservation prior, not newly observed
keypoints. Actual video masks are withheld for silhouette validation. Independent
landmark/optical-flow tracking is deferred in this first ablation.

The fixed settings and acceptance gates are in
`experiments/out/sam_body4d/human-roll-trajectory/protocol.json`. Four synthetic
placements of the saved known-run articulation test clean/noisy input and real
depth travel. A separate saved-fall fit uses its own existing inferred floor
normal and opening hold, with identical solver settings. No parameter sweep.

The old .03-unit limit still rejects the short smoothing candidate. This separate
scene-constrained fit has a preregistered .35-unit correction ceiling plus image,
control, temporal and visual checks; a larger correction alone cannot qualify it.

The unbounded fit reduces the maximum depth step by 85.5%, but fails image
preservation narrowly: p95 3.041 px (limit 3), max 10.336 px (limit 10). It stays
rejected. One evidence-based feasibility follow-up takes the largest single
global fraction of the solved correction satisfying both original image bounds.
This is a deterministic line search on the saved result, not an optimizer or
weight sweep. Recheck every other gate and retain the original failure.

## Result: bounded position improvement, diagnostic Salvage transfer

The global feasible-step fraction is 0.96522519. The separate bounded output
passes every original numeric gate: maximum depth step 0.259657 → 0.042499
(83.6% reduction), maximum total position step 0.260872 → 0.123102, image shift
p95 2.937 px and max 9.990 px. Maximum position correction is 0.226144 native
units. Every array except camera translation and its projected 2D points remains
bit-identical across all 145 frames. Held-out mask IoU mean decreases from
0.832118 to 0.828974, within the frozen preservation bound; this is a tradeoff,
not improved silhouette accuracy. Maximum inferred support residual remains
0.183703 units, so ground/contact recovery is not solved.

All four synthetic known-motion controls pass, including intentional depth travel.
Clean maximum position error stays below 0.002 units; noisy controls below 0.004.
These validate the root optimization on synthetic observations, not real-video
world geometry. The saved fall's maximum depth step improves 45.5%, with less
than 1 px p95 projection change and essentially unchanged mean silhouette. It
does not reach the roll's 70% improvement threshold; its failed gate is retained.
Sampled matched fall views preserve the action. No shared default is promoted.

Two-view roll samples preserve inversion and the upright finish. After that
review, the bounded source was transferred onto the original Salvage conditioned
SkinTokens rig without changing the geometric mapping or skin. The previous fall
preview hash and every saved known-run transfer array remain unchanged. No new
GPU, source generation or SkinTokens inference ran.

The target renders contain all 145 frames at 24 FPS. Native Blender action bake
checks pass at every integer frame (maximum joint error 2.024e-7); rendered target
minimum Z is -1.192e-7. However, the target needs up to 0.232125 units of floor
lift at frame 45 and a maximum 0.041967-unit lift step into frame 44. This large
correction and visible hand/floor gaps prevent contact-quality acceptance. The
constant camera-up mapping, target proportions and inherited hand orientations
still require diagnosis; floor clearance is not a believable-contact solver.

Artifacts: `experiments/out/sam_body4d/human-roll-trajectory-bounded/comparison.mp4`
shows raw/bounded human motion; `experiments/out/salvage_sam_roll/comparison.mp4`
shows source/recovered human/Salvage from two views. `salvage-roll.blend` contains
the baked diagnostic action. Hash-bound workflow reviews preserve the unbounded
rejection, bounded source qualification and target's `needs_review` status.
Review is sampled-frame visual inspection, not continuous playback, engine,
subframe, collision, skin deformation or user acceptance.

## Follow-up: user-liked roll, ending cleanup

The user described this exact rigged preview as looking really good, with ending
stutter still outstanding. A [separate bounded ending cleanup](salvage-sam-roll-ending.md)
preserves this baseline and reduces late articulated jitter. Do not attribute
that user feedback to the subsequent cleanup or to production acceptance.
