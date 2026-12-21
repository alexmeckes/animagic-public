# Salvage jump: shirt/overalls skew from missing leg heading

User feedback: the jump is “not bad,” but the shirt leans to one side. The frozen
pose audit found an orientation bug in the jump generator: thigh/calf direction
alignment omitted the actor's heading. Joint heads followed the turn correctly,
while rotations around the leg axes did not. Vertices blending torso and leg
influences therefore twisted during the turn, including the shirt and overalls.

## Controlled correction

Only `experiments/salvage_jump_motion.py`'s leg rotation construction changes.
Align each leg segment from its heading-rotated rest direction, then compose that
correction with heading. Previously it aligned directly from world rest, losing
the turn around nearly vertical legs. No weights, geometry, root path, phase
times, fitted parameters, arm/wrist rotations or video observations change.

The previous fitted jump remains immutable at
`experiments/out/salvage_jump/candidate.npz`. The exact previous generator is
preserved as `experiments/out/salvage_jump_heading_fix/baseline_solver.py`; its
hash matches the old protocol's solver hash. The live generator has changed, so
the earlier protocol's live-source hash is intentionally superseded by this
repair. Use that archived source to inspect the original implementation.

One code correction and one regenerated candidate ran, without a refit or weight
search. This is local authored-motion repair on the existing SkinTokens rig; no
new fal or remote GPU call occurred. Original five-second, 24 FPS turning jump,
Z-up coordinates, rig-unit scale, source camera and final hold are retained.

## Evidence

`audit_jump_heading.py` checks a known property independent of video labels:
rotating the same articulation must rigidly rotate its skinned mesh. It tests
−45°, 90° and 180° headings on two parameter sets and seven phases. Before the
fix, joint positions passed while maximum mesh error reached 0.20544 rig units.
After the fix, maximum mesh error is 1.26e−16. This validates heading consistency
for these controls, not arbitrary animation or original binding quality.

| Measure | Previous fitted jump | Corrected heading |
| --- | ---: | ---: |
| Held-out source mean error, px | 27.9675 | 27.9624 |
| Silhouette error | 0.2364 | 0.2302 |
| Maximum integer-frame mesh penetration | 0.002206 | 0.000155 |
| Leg edge stretch p99 | 1.7780 | 1.4411 |
| Leg edge stretch maximum | 8.4533 | 6.9248 |
| Arm edge stretch p99 | 1.22274 | 1.22383 |
| Left stance surface height, mean absolute | 0.000161 | 0.000021 |
| Right stance surface height, mean absolute | 0.001027 | 0.000066 |

All joint positions remain equal to numerical tolerance. Rotations outside the
four thigh/calf bones are byte-identical. Full support, flight, source and strain
measurements are in `metrics.json`. The small arm strain regression is retained;
worst leg stretch remains high and is not deformation approval. Vertices selected
by the cyan shirt texture move by up to 0.0564 rig units under the corrected leg
rotations, confirming that the influence problem reaches the visible shirt.

Codex reviewed the original/corrected final source-view render at frame 90: the
bib, shirt edge and overalls silhouette are visibly straighter. This supports the
reported visual cause in addition to the rotation control. Normal/slow continuous
visual playback is not claimed. The saved native animation is independently
reloaded and checked at integer/half frames; exact values are in
`candidate-native-playback-audit.json`. Original scene topology/UV warnings and
independent skin challenge poses remain unqualified.
Between-frame penetration remains about 0.005773 rig units, essentially unchanged
from the previous bake despite the integer-frame improvement.

## Artifacts and decisions

Outputs: `experiments/out/salvage_jump_heading_fix/candidate.npz`,
`candidate.blend` (action `JumpHeadingFixed`), `preview.mp4`, `comparison.mp4`,
`orthogonal.mp4`, and `comparison-phases.jpg`. The source/previous render links
point to preserved original artifacts. The comparison contains the same source,
previous fit and corrected fit at matching times. `review-hashes.json` binds
source snapshot, current solver, audit, review and output files.

Reviewer: Codex, 2026-09-13. Decisions:

- Heading consistency: accepted for the executed exact rotated-articulation controls.
- Shirt/overalls skew: correction retained based on the fixed-frame comparison.
- Joint trajectory / wrists / ending: preserved, with scoped native bake checks.
- Contact/deformation: improvements retained; residual strain and subframe behavior
  remain explicit limits, not finished animation approval.
- Engine export and broad generalization: not checked.
- User acceptance: the earlier jump received positive feedback with a shirt issue;
  no acceptance of this new correction is inferred.

This local jump-generator bug fix is supported by exact controls. It does not
promote an animation prior or a learned/GPU decoder default. The workflow lesson
is to check the full skinned surface under known heading changes: correct joint
positions alone cannot detect missing limb twist.

Reproduction: run `experiments/audit_jump_heading.py` against the saved baseline
snapshot and current generator, then `render_jump_heading.py`,
`review_jump_heading.py` and `preview_jump_heading.py`. The audit overwrites only
this repair's candidate, so preserve this directory before repeating it.
