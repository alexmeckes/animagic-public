# Salvage neck placement with locked head facing

**Decision: reject for animation delivery; retain the reachability diagnosis.**
Codex review, 2026-09-12; not user acceptance. Neck fitting improves placement
somewhat, but cannot reconcile the selected facing with the frozen upper body
on this rig. The whole fall remains incorrect.

## Experiment

Same Salvage character and one-shot source video, using the saved SkinTokens
rig and [head-structure facing estimate](salvage-head-structure.md). Local CPU
fitting and Blender review only; no new fal, SkinTokens or remote GPU inference.

Only the Neck local rotation is fitted. Head local rotation compensates so its
**global orientation remains exactly fixed** to the prior estimate. Bone
lengths, neck base, root, torso, arms, legs, skin weights and every joint position
except Head remain fixed. The neck-to-head spacing is 0.050757 rig units.

Five interior rotation knots at 45, 49, 53, 57 and 64 use smoothstep interpolation
with zero corrections at 38 and 68. Neck correction norms are bounded below
1.2 rad (68.75°). One 300-step fit uses original-image head bounding-box centers
and extents, with small depth, rotation and acceleration priors. The model loss
projects all dominant-head vertices; independent review uses a depth-rendered
visible head mask. This distinction matters around occlusion.

Three known-neck controls precede the real fit. Mean recovered Head-position
error is 0.00326 rig units, versus 0.01665 initially; individual final errors
are 0.00611, 0.00207 and 0.00159. Head orientation is preserved to floating-point
precision. Controls validate local recovery, not unique monocular depth.

A JSON serialization error occurred after controls completed: source-bound
values included NumPy integers. Casting those values and adding a checked
resume entrypoint fixed reporting; completed controls were reused. The protocol
records that code amendment. No loss weights, budget or fit data changed.

## Evidence and assumptions

Observed evidence is the original head component at frames 45, 49, 53, 57 and
64. The source camera, mesh proportions, skin-region mapping, baseline upper
body and saved facing estimate remain assumptions. The facing estimate is
experimental; locking it is a controlled test, not acceptance of its truth.
Held-out source labels at 8, 38, 60 and 105 are excluded from fitting.

The old crown annotation/proxy is an additional uncertainty: a fixed material
point at the rest-pose crown need not remain the visible top of a bowed cap.
Its large pixel error alone does not establish impossible source placement.
The reachability result below instead bounds the head-box fitting objective.

## Results

Lower is better in the following table. Source pixels are native 1280×720.

| Metric | Curve baseline | Facing estimate | Neck fit |
| --- | ---: | ---: | ---: |
| Mean visible head-center error on fit frames, px | 29.45 | 55.32 | 41.10 |
| Frame 53 head-center error, px | 3.81 | 48.09 | 40.99 |
| Frame 60 head-center error, px | 65.96 | 116.32 | 110.31 |
| Original held-out landmark mean, px | 44.16 | 49.37 | 49.18 |
| Normalized structural cost | 0.2744 | 0.1600 | 0.1731 |
| Maximum hand penetration, rig units | 0.00347 | 0.00347 | 0.00347 |
| Maximum full-mesh penetration | 0.00879 | 0.00879 | 0.00879 |
| Head/neck edge stretch max | 2.391 | 2.245 | 2.416 |
| Head vertex acceleration max, rig units/s² | 21.79 | 32.00 | 27.71 |

Placement improves 25.7% on fit-frame head centers versus the facing estimate,
but only 5.2% on held-out frame 60. Original landmark error remains worse than
the curve baseline. Normalized structure and worst edge stretch regress versus
the facing estimate. Camera perspective, visibility and neck deformation can
change the head mask even when global head rotation stays fixed.

Original and alternate mesh views at 45, 53, 60 and 64 show modest placement
changes. The bow is retained, but the head remains misplaced. This is not a
convincing whole-action improvement or a skin-quality approval.

## Why more neck fitting is insufficient under these assumptions

For each head vertex, fixed head orientation and body transforms give
`vertex = constant + neck_rotation × vector`. Its unrestricted reachable set
is a sphere. Projecting each sphere gives conservative image-coordinate
intervals; allowing the vertices to move independently enlarges the feasible
set further. These intervals produce a generous bound on the all-head-vertex
bounding-box center used by the fitter.

Even this relaxed set cannot put that center closer than **33.8 pixels at
frame 53**, **97.9 pixels at frame 60**, or **79.0 pixels at frame 64** to the
source target. These bounds allow every neck direction, beyond the configured
68.75° correction limit. A seeded geometric sanity check confirms 128 sampled
neck rotations per frame remain inside the computed intervals.

This is a feasibility limit for the fixed camera, rig, upper body and head
orientation in this experiment. It is not a universal limit for visible masks
under arbitrary occlusion, proof that the SkinTokens neck is wrong, or proof
that the source motion is impossible. At least one frozen assumption must be
relaxed to reconcile placement. Stretching the neck to force a match would
conceal that conflict.

## Validation and artifacts

Head global rotation changes by at most 1.0e-15 in matrix entries. All other
joint positions, body/hand vertices without neck/head influence, and all bone
lengths pass numerical preservation checks. Hand mesh is exactly unchanged;
bone-length error is at most 1.12e-16 rig units. Frames outside 39–67 are
unchanged to precision. Blender agrees with saved FK within 8.2e-8 rig units.

Review used sampled original/alternate mesh frames and image overlays.
Normal/slow videos were generated and fully decoded for integrity, not
continuously visually reviewed. No export, reimport, engine review or solver
default promotion was performed. The fitter still consumes manually reviewed
source evidence; it is not an automatic detector or a new GPU pipeline run.

Artifacts under
[`experiments/out/salvage_neck_placement`](../../experiments/out/salvage_neck_placement):

- [Character comparison](../../experiments/out/salvage_neck_placement/comparison.mp4),
  [slow comparison](../../experiments/out/salvage_neck_placement/comparison-slow.mp4),
  [alternate view](../../experiments/out/salvage_neck_placement/other-view.mp4).
- [Reachability overlay](../../experiments/out/salvage_neck_placement/reachability-overlay.jpg),
  source bounds, controls, candidate motion, full mesh caches, raw placement and
  structural metrics, geometric bounds, render audit and validation.
- `protocol.json` records inputs and solver settings; `review-hashes.json`
  binds the exact reviewed artifacts and report.

The next bounded fit should consider upper-body placement, neck and head
orientation together, with source-supported hand/contact constraints and the
facing estimate treated as uncertain evidence. Check kinematic feasibility
before locking a normalized-image orientation into subsequent stages. Retain
the body/hand regression checks rather than compensating silently through skin
deformation or bone scaling.
