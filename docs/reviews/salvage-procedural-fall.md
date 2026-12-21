# Salvage whole-action procedural fall trial

The whole-action search and Blender bake work, but the selected motion fails the
source-action and deformation review. Retain this as an experimental implementation;
do not promote the animation or change pipeline defaults. Agent review: Codex,
2026-09-12. No user acceptance is inferred.

## Intent and provenance

Experimental video-conditioned procedural fitting of the Salvage character's
forward fall, with root motion and a terminal hold. Source frames 0–119 at 24 FPS
are a five-second one-shot. World Z is up; character forward is −Y. Distances
remain rig units. This is an authored action prior fitted to video, not recovered
arbitrary 3D motion or a dynamics simulation.

The original SkinTokens rig and weights were reused unchanged. Search and fitting
ran locally with Torch on CPU and a mesh rasterizer; Blender 5.1.1 rendered and
baked the action. No new fal, SkinTokens or remote GPU inference ran. The older
GPU-derived curve result is the immutable comparison, not a search seed.

Artifacts are in `experiments/out/salvage_procedural_fall/`: `candidate.npz`,
`candidate.blend` (action `VideoFit_ProceduralFall_Candidate`, Blender frames
1–120), `candidate-preview.mp4`, `comparison.mp4`, `comparison-slow.mp4`, and
`other-view.mp4`. `protocol.json` freezes inputs and scope; `review-hashes.json`
binds this review to exact artifacts and dependencies.

## Controlled experiment

Hypothesis: whole-body phase controls and analytic two-bone arm IK provide a
better starting point than isolated repairs to decoded poses. The fixed budget
was one default plus 256 Sobol samples (seed 23), full-mesh silhouette scoring of
the best 16, and 180 Adam steps for each of the best four. Twenty-two bounded
parameters control direction, travel, reach/impact/settle timing, body pitch and
height, hand targets, elbows, legs, head and rebound. There are no independently
fitted per-frame bone poses.

The numeric objective combines projected landmarks, floor penetration, hand
height/sliding and unreachable IK targets. Shortlisting and final selection add
whole-character silhouette error with weight 2. Refinement uses the numeric
objective only. All original fit labels and eight fit silhouette frames were
used; the existing held-out frames 8, 38, 60 and 105 were excluded. These repeatedly
reviewed frames are development checks, not fresh generalization evidence.

Camera, original character mesh/skin and annotations were fixed. The authored
phase family, hand plants, paired limb motion and ending are priors. Hidden limb
depth, true contact normals, camera accuracy and source shape drift remain unknown.
Landmarks include approximate surface correspondences rather than exact joint
centers. Artificial views supply no independent ground truth in this trial.

An initial hand-path knot-count error stopped preflight before search. Its log is
retained; the duplicate knot was removed and an explicit count assertion added.
There were no additional searches after the declared budget.

## Results

Lower is better for all listed metrics. Pixel errors use the native 1280×720
source. Distances and acceleration use rig units and seconds; stretch is a ratio.

| Measure | Curve baseline | Default template | Selected template |
| --- | ---: | ---: | ---: |
| Fit landmark mean, px | 13.31 | 94.43 | 61.50 |
| Held-out mean, px | 44.16 | 104.15 | 71.14 |
| Held-out maximum, px | 140.66 | 289.90 | 275.77 |
| Silhouette error | 0.196 | 0.325 | 0.382 |
| Maximum mesh penetration | 0.00879 | 0.02433 | 0.00370 |
| Left hand support sliding speed | 0.02671 | 0.00807 | 0.00223 |
| Right hand support sliding speed | 0.03847 | 0.00815 | 0.00267 |
| Arm edge stretch, p99 | 1.487 | 1.699 | 1.798 |
| Leg edge stretch, p99 | 1.784 | 1.339 | 1.304 |
| Head edge stretch, p99 | 1.379 | 1.203 | 1.179 |
| Maximum vertex acceleration | 26.10 | 8.94 | 9.18 |

Search improves the default's landmark fit but worsens its silhouette. The older
curve remains closer to the source. Static hand targets partly explain lower
sliding; they do not establish correct palm orientation or believable support.
Contact auditing preserves the source intervals 50–61 and 74–119 across candidates.
Regional and per-frame evidence is in `metrics.json`.

Sampled visual review of `skeleton-review.jpg`, `mesh-phases.jpg`,
`alternate-phases.jpg` and wider frame 53 shows a controlled lowering/plank rather
than the reference fall. Forward reach and weight transfer are insufficient;
hands/wrists are unnatural and arm deformation worsens. Source-camera renders
place hands at the lower frame edge; the separate 40 mm preview gives more room.
Comparison/scoring cameras remain unchanged. Normal and slow videos were encoded
and decoded for integrity, but continuous visual playback was not reviewed.

The saved Blender action was reloaded independently and checked at 239 integer
and half-frame times. Maximum integer joint discrepancy is 1.32e−7, bone-length
error 1.89e−7, and penetration 0.00370. Maximum half-frame departure from the linear
joint midpoint is 0.00194. Final source frames 110–119 have zero sampled motion.
These establish bake integrity and the imposed hold, not natural motion.

## Stage decisions and next evidence

| Stage | Decision | Evidence and reason |
| --- | --- | --- |
| Intent / rig | accepted for this trial | Frozen protocol and generator checks; original binding retained |
| Source / visibility | needs_review | Single source view and reused labels; hidden depth unresolved |
| Whole-body motion | rejected | Source fit regression and controlled-lowering action in phase reviews |
| Contacts / temporal behavior | rejected | Low sliding and acceleration do not resolve unnatural support |
| Deformation | rejected | Arm stretch regression and wrist posture; independent challenge poses not checked |
| One-shot ending | accepted for imposed hold only | Zero motion on frames 110–119; natural settling not established |
| Engine / export roundtrip | not_checked | Native Blender reload checked; no engine or GLB qualification |

Reviewer for these decisions is Codex, 2026-09-12; evidence is hash-bound by
`review-hashes.json`. Technical status: completed with finite poses and native bake
checks passing. Animation delivery: rejected. Generalization: not established.
Earlier rejected candidates retain their status; this experiment does not approve
them or alter their evidence.

The next hypothesis should improve the candidate motion family: use a qualified
whole-body fall/contact seed or a richer reach–impact–collapse sequence, and verify
the default motion visually before searching. Several selected controls approach
their bounds. More samples of this same template are not justified by these
results. Joint source-fidelity and contact-orientation requirements should prevent
a lower aggregate score from silently accepting a worse action.

Reproduction scripts: `experiments/salvage_procedural_fall.py`,
`experiments/review_salvage_procedural_fall.py`,
`experiments/render_salvage_procedural_fall.py`, and
`experiments/preview_procedural_bake.py`. Preserve this output directory before
rerunning scripts, which write candidate artifacts in place.
