# Deckhand: anatomical hinges and uncertain depth

The constraint bundle passes its articulation and export checks, but **does not
substantially improve the fall**. The skeleton still spreads its arms in the
second view. Keep the candidate as diagnostic evidence; it is rejected for
delivery and is not a new pipeline default.

## Frozen trial

Novel-motion video reconstruction on the same conditioned SkinTokens deckhand,
same AI fall, and same corrected MoCapAnything predictions. The baseline is the
[previous direction candidate](salvage-mocapanything-kinematic.md), not the rejected
endpoint fit. All 64 frames and 12.8 FPS timing are preserved. Playback intent is
a five-second one-shot fall into a prone hold. Root translation stays fixed.

`experiments/out/salvage_mocapanything_hinges/protocol.json` freezes the input and
script hashes, anatomy, configuration and one-fit budget before execution. The
trial uses CPU Torch/NumPy/SciPy only: no new video, learned-model inference, GPU
service, donor animation, rig or skin changes. Previous candidates are preserved.

Hypothesis: hard anatomical hinge axes and bounds, fixed-length segment directions,
and weaker camera-depth evidence can remove implausible bending. This is one
constraint bundle, not an ablation that identifies each component's contribution.

- Derive elbow axes from the actual forearm vectors and forward (-Y), knee axes
  from shin vectors and backward (+Y). Transport axes with the parent rotation.
  Do not use this rig's upward-pointing bone tails as anatomical segment directions.
- Elbow flexion is bounded to 0–150 degrees; knee flexion to 0–145 degrees. These
  are character-specific priors, not measured articulation limits.
- Fit normalized segment directions with weight 1, positions with weight 0.1,
  initializer rotation with weight 0.003 and rotation acceleration with weight 0.01.
  Weight squared camera-depth residuals by 0.1 relative to camera X/Y.
- Retain free shoulder/hip rotations with a weak baseline prior. Leaf local
  orientations remain identity. These choices do not recover twist or hand pose.

All target components—including camera X/Y—are **model-inferred**, not accepted
pixel detections. The depth weight is a declared prior, not calibrated confidence.
There is no floor/contact or body-balance constraint in this test.

## Controls and execution

Before fitting, 24 actual-rig skeleton controls cover each hinge at rest, 90 degrees
and its maximum, both upright and after a 90-degree root rotation. Independent
scalar Rodrigues calculations verify distal positions and bend signs; BVH FK
verifies the actual hierarchy. All pass. Saved two-view 90-degree and limit pose
sheets were visually inspected. These are skeleton renders, not mesh deformation
tests or a known-motion recovery benchmark.

One CPU LBFGS solve uses a 160-iteration budget, 166 objective evaluations including
line search, and 0.286 seconds of optimization time. No configuration sweep ran.
Proper rotations and fixed lengths pass: maximum length error `2.58e-15`, rotation
orthogonality error `3.97e-14`, and BVH reimport position error `1.91e-6` rig units.
Local hinge off-axis error is below `4.5e-16` radians. The rendered comparison
decodes as 64 frames, 1500×360, 12.8 FPS and exactly five seconds.

## Results and regressions

Errors are in rig units against frozen model estimates, not ground truth.

| Region | Before camera X/Y error | After camera X/Y error |
| --- | ---: | ---: |
| Torso/head | 0.01000 | 0.01199 |
| Left arm | 0.05242 | 0.05620 |
| Right arm | 0.05994 | 0.05859 |
| Left leg | 0.05929 | 0.05789 |
| Right leg | 0.05319 | 0.05292 |
| Whole body | 0.04361 | 0.04429 |

Mean 3D residual increases from 0.06135 to 0.06225 (1.5%). Mean joint acceleration
increases from 2.150 to 2.227 rig units/s² (3.6%). The temporal regularizer therefore
does not establish smoother joint trajectories. Torso/head and left-arm projected
agreement regress. No numerical fidelity or smoothness improvement is claimed.

The hinge restriction changes parent orientations much more than joint positions:
median local rotation changes are 43.4 degrees at the left upper arm, 36.6 at the
right upper arm and 60.9 at the right thigh, while mean joint displacement from
baseline is only 0.00665 rig units. These measure total rotation changes, not pure
twist. They support the interpretation that freely rotating parents can absorb
the hinge restriction while preserving essentially the same questionable pose.

Agent review of phase, transition and worst-residual sheets finds a similar broad
upright/fall/prone sequence and persistent arm spreading in the 90-degree view.
The initial far arm remains extended despite the source's relaxed stance; landing
limbs and hand orientation remain unconvincing. Exact local hinge compliance does
not establish an anatomically plausible world-space bend plane.

## Decisions and next evidence

Reviewer: Codex agent, 2026-09-12. `workflow_review.json` binds the decisions to
artifact hashes. Normal and half-speed previews are generated; actual agent visual
evidence is the sampled two-view sheets, not continuous or target-engine playback.

| Stage | Decision |
| --- | --- |
| Frozen inputs / known articulation controls | accepted technically |
| Fixed lengths / bounded hinges / BVH roundtrip | accepted technically |
| Whole-body source fidelity / motion | rejected for delivery |
| Root travel / floor contacts / deformation / engine | not_checked |
| One-shot ending | needs_review; prone phase exists but settling is unresolved |
| Generalization / shared default promotion | not established |

No user acceptance is inferred. Do not fit skin around this skeleton or rerun the
same GPU inference to address a constraint-layer failure. A next hypothesis needs
evidence for shoulder/hip orientation and body-relative bend planes, with known
articulated recovery controls, or verified visible joint observations that can
challenge the model's incorrect limb directions. Adding hinge limits alone has
now been tested and is insufficient on this case.

## Reproduction

The runner refuses to overwrite a prepared or fitted trial. Preserve this output
and explicitly choose a new output directory before any new fit.

```sh
.venv/bin/python experiments/salvage_mocapanything_hinges.py prepare
.venv/bin/python experiments/review_salvage_hinges.py --controls
# Inspect the known articulation sheets before fitting.
.venv/bin/python experiments/salvage_mocapanything_hinges.py fit
.venv/bin/python experiments/review_salvage_hinges.py
```
