# Cyclic hidden-limb completion — 2026-09-11

Implemented a reusable, opt-in completion stage and evaluated it on the original
Salvage deckhand rig/skin. Numerical recovery improves, but the exported run is
**still visually rejected by Codex**. This is a useful algorithmic increment,
not a finished animation or a promoted production default.

## Controlled hypotheses and retained failures

1. A full independent run exemplar initialized and regularized the solver.
   RobotExpressive Running supplied the prior; a different Soldier Run supplied
   numerical evaluation truth. First trial retained a static +0.562 model-unit
   root offset and fitted the wrong cadence. Removing that constant offset while
   retaining root variation fixed timing, but hidden-limb errors still regressed.
   Both trials remain under `experiments/out/salvage_motion_prior/benchmark` and
   `benchmark_registered`. The full-exemplar solver prior remains experimental.
2. Fit periodic local rotations from accepted observations of the same limb;
   when it is entirely hidden, use the opposite limb at half-cycle phase. This
   improved the controls but direct insertion caused an acceleration regression
   at source leg-gap boundaries. That trial is retained in `completion_benchmark`
   and `source_completion/completed`.
3. Anchor the inferred curve to observed pose and motion at each gap edge using
   cubic Hermite corrections in a rotation residual chart. Leading/trailing gaps
   use one-sided residual continuation. This removes the measured acceleration
   regression while retaining a smaller improvement on the gap control. The
   final evidence is `completion_anchored_benchmark` and `source_completion/anchored`.

The external exemplar came from the official Three.js
[RobotExpressive asset](https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/RobotExpressive/RobotExpressive.glb).
The [official example attribution](https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/webgl_animation_skinning_morph.html)
credits Tomás Laulhé, modifications by Don McCurdy, under CC0. Source hashes,
Blender extraction, retarget checks and a source preview are saved in `reference/`
and `retarget.json`. The source animation bake agrees within 7.61e-6 model units;
primary retargeted segment direction errors are below 1.5e-6 degrees. These checks
do not certify the style or target skinning.

## Frozen numerical controls

Thirty-six frames, identical original target rig, original accepted observations,
saved baseline solutions, no skin changes or further solver iterations. Cadence
was fitted to visible tracks against the independent Robot exemplar, approximately
17 frames versus the retained truth's 16.8. Evaluation truth never enters fitting
or completion. The retargeted Soldier control is a numerical recovery fixture,
not an approved human-authored run for this target.

Errors below are mean target-region vertex distance as percent of rig diagonal,
averaged across the whole interval, including observed frames in the gap case.

| Case | Baseline | Final completion | Relative error reduction |
| --- | ---: | ---: | ---: |
| Observed leg control | 2.693 | 2.693 | unchanged |
| Missing 12-frame leg interval | 4.163 | 3.951 | 5.1% |
| Entirely hidden leg | 10.090 | 8.078 | 19.9% |
| Entirely hidden arm | 15.996 | 14.684 | 8.2% |

Unaffected-region errors and frozen bone transforms are exactly unchanged. The
arm's remaining absolute error is large. Generalization to the saved fox,
raccoon and goat cases, other actions and other rigs has not been established.

## Actual source application

Reused the neutral-restart baseline and selected its previously established steady
source interval, frames 84–167 at 24 fps. The original video, tracks, 45-bone rig
and skin were preserved; no new generation, remote tracking or GPU solve occurred.
The visible-track cadence fit was 26.899 frames. Completed all 84 far-arm frames
and 16 far-leg gap frames. A limb is considered insufficiently observed below
four accepted points with more than 25% subtree influence; this is an evidence
heuristic, not anatomical or depth certainty.

| Measurement | Baseline | Final completion |
| --- | ---: | ---: |
| Far upper-arm angular range from first pose | 9.07° | 22.89° |
| Peak mesh acceleration, % diagonal/s² | 1908.33 | 1587.88 |
| Accepted source median error | 2.336 px | 2.340 px |
| Sparse far-arm accepted-point median error | 3.126 px | 4.597 px |
| Far lower-leg peak edge strain | 127.04% | 138.42% |
| Ground penetration, % diagonal | 4.43 | 4.43 |

The sparse far arm has only 32 accepted point-frames across the interval; each
frame has at most one. Its fidelity regression remains visible in the report.
Observed bone transforms are byte-exact, but vertices with mixed influences can
move, so this is not a claim that every accepted pixel remains unchanged.

GLB export/reimport passes transfer checks (peak 0.0000686% diagonal). Fixed front,
side and opposite previews and normal/half-speed comparisons are saved. Codex
inspected phase sheets and consecutive opposite-view frames around the fastest
far-leg transition. The hidden arm now moves but retains an overly spread posture
from the observed donor. Boots remain distorted, and far-leg strain regresses.
No continuous target-engine, subframe or loop acceptance is claimed. The 84-frame
interval is a diagnostic excerpt, not a certified seamless loop.

[Before/after video](../experiments/out/salvage_motion_prior/source_completion/anchored_review/comparison.mp4)
· [Half speed](../experiments/out/salvage_motion_prior/source_completion/anchored_review/comparison_half_speed.mp4)
· [Source measurements](../experiments/out/salvage_motion_prior/source_completion/anchored_evaluation.json)
· [Control results](../experiments/out/salvage_motion_prior/completion_anchored_benchmark/report.json)

## Reusable workflow entry point

`animagic complete-cyclic RIG_DATA MOTION OBSERVATIONS PROFILE OUT` writes a new
motion NPZ, BVH, completion report and hashed input protocol. It never overwrites
an existing output directory. The motion and effective observation cache must
have identical frame intervals, fps and correspondence. Profile fields declare
`action: alternating_cyclic`, `coordinates: X-left Z-up`, `period_frames`,
`period_source`, and explicit disjoint anatomical `pairs`.

For this source only, use `profiles/salvage-source-cyclic-completion.json`,
`source_completion/baseline/motion.npz`, and `source_completion/observations.npz`.
Its cadence is not a universal default. The algorithm requires an identity
armature in declared X-left/Z-up space. It abstains when neither limb has enough
observed cycles and phase coverage. It does not establish whether an observed
limb has the right depth, joint orientation, motion style or skinning.

Run completion **after motion recovery, before motion/contact and deformation
review**. Recheck source fidelity, temporal boundaries, actual skin and export.
A good donor motion is necessary; observed coverage alone cannot qualify it.
Alternating mirroring is invalid for bounds, turns and asymmetric gestures.
Do not use the completion score to bypass an unqualified rig or rejected motion.

Validation: **133 tests pass**, including absent/gapped/observed motion, no use of
missing poses as evidence, insufficient-coverage abstention, small-cycle phase
coverage, gap-boundary continuity, origin registration, saved-stage provenance,
input mismatch rejection and output preservation. The shared command reproduces
the source motion used by the exported candidate.

The next substantive problem is the **visible arm's 3D reconstruction**, which
still fits 2D evidence while spreading laterally. Test that skeleton layer against
independent arm-motion evidence before asking completion to propagate it. Preserve
these motions for separate fixed-motion binding tests. Do not launch another
skin-weight or cadence sweep to hide the remaining failure.
