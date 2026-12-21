# Salvage walk: lower arms and source-driven swing

The latest head-stabilized walk retained outward arms; the user rejected their
stiff, raised appearance. Two bounded local arm trials lower the arms on the same
character. The second avoids most of the first trial's visible overalls overlap,
but neither is a finished source-faithful walk. No pipeline default is promoted.

## Intent and provenance

Video reconstruction, original five-second walk-in-place then stop, 64 frames at
12.8 FPS, source 120 frames at 24 FPS. The original SkinTokens GLB, binding,
MoCapAnything predictions and head stabilization are reused. These trials ran
local CPU fitting and Blender rendering only: no new GPU inference, SkinTokens,
fal generation or skin optimization. The work belongs after motion inference
and before whole-body motion/deformation approval.

Baseline: `experiments/out/salvage_walk_head_stability/stabilized.npz`.
First trial: `experiments/out/salvage_walk_arm_swing/candidate.npz`.
Clearance follow-up: `experiments/out/salvage_walk_arm_clearance/candidate.npz`.
Each folder contains the frozen protocol, input hashes, source observations,
parameters, metrics, preservation audit, render audit, comparison videos and
`review-hashes.json`. Baseline render reuse is byte verified. Original artifacts
are preserved. The inherited `inferred_position` array is upstream provenance;
only `position` and `R` describe the fitted motion.

## Evidence and assumptions

| Region | Observations | Prior / uncertainty |
| --- | --- | --- |
| Near L hand | Largest blue connected component, all 64 selected source frames | Manually reviewed y=330..549 hand band excludes boots. Mean visible pixels approximate mean hand surface, not wrist joint. |
| Far R hand | 15 sufficiently large, separate left-side components | Side identity inferred from camera and appearance; source duplicates colors across sides. Occluded frames have no observation. |
| Arm orientation | Hand surface positions constrain image-plane motion | Gravity-down reference, bounded abduction, modest elbow flex; palm follows forearm. Depth and twist are unmeasured. |
| Body / head / legs | Saved baseline | Held fixed, including unresolved lean and foot behavior. Their nonarm mesh is exactly unchanged. |
| Clearance | Frozen body/leg mesh lateral envelope | Conservative slab ignores forward/back clearance and is not an exact collision detector. Includes overalls weighted to thigh bones. |

The first trial uses 17 temporal knots for two shoulder swings, abductions and
elbow flexions; linear interpolation gives 64 frames. A soft opposing-swing prior
supplies limited hidden-side information. Every fourth observation at offset two
is excluded from fitting. This gives 16 near and four far evaluation samples;
these are same-video exclusions, not independent 3D validation. After examining
the first trial, these exclusions are development checks for the follow-up.

Each trial has one 400-step CPU float64 Adam fit, no parameter sweep. The second
changes the allowed abduction range and adds a distal forearm/hand clearance
penalty based on the frozen body's lateral extent. Its initial hypothesis is
recorded before fitting and responds to visible penetration in the first trial.

## Results and regressions

| Measurement | Head-stable baseline | Relaxed-arm trial | With clearance |
| --- | ---: | ---: | ---: |
| Near hand excluded-frame mean error, native px | 20.26 | 19.33 | 34.70 |
| Near hand excluded-frame worst error, px | 51.78 | 58.57 | 80.94 |
| Far hand excluded-frame mean error, px | 132.92 | 42.51 | 53.95 |
| Far hand excluded-frame worst error, px | 138.30 | 45.99 | 61.75 |
| Mean wrist lateral offset from shoulder, rig units | .1954 | .0100 | .0655 |
| L arm edge stretch max | 1.486 | 1.827 | 1.788 |
| L arm edge stretch p99 | 1.066 | 1.193 | 1.213 |
| R arm edge stretch p99 | 1.142 | 1.210 | 1.202 |
| R arm peak vertex acceleration, units/s² | 42.58 | 6.77 | 6.77 |

Clearance follow-up shoulder swing spans approximately 66° near and only 17° far.
The far arm remains too persistently forward. Sparse observations of that hand
occur primarily in its forward phase, so smooth interpolation plus a weak
opposition prior does not reconstruct its hidden return swing.

The clearance slab's worst full-hand violations decrease from .1324 to .0199 rig
units near and .0528 to .0027 far. These are conservative envelope residuals,
not measured triangle penetration depths. Nonzero residuals remain; the penalty
uses a vertex subset, while this audit includes every dominant hand vertex.
The gross missing-hand appearance improves in the inspected views. The near
hand's source agreement worsens substantially and both arms retain deformation
regressions. Moving shoulders are frozen even as the baseline torso leans; this
can force extra abduction to clear the body.

All nonarm global rotations, fixed joint positions and vertices with no arm
weights are exactly unchanged. Changed arm bone-length error is below 6e-17;
rotation orthogonality error is below 5e-15. Blender head-position parity is
checked at every rendered frame. These checks validate representation and
preservation, not action quality.

## Review and delivery

Codex agent, 2026-09-12: inspected synchronized source/before/after phase sheets,
both camera views and a 16-phase candidate sequence. The relaxed trial is
rejected for visible body overlap. The clearance candidate is retained for
comparison, with partial improvement in arm carriage; it is not approved as
finished motion. Normal and half-speed MP4s were encoded and verified at 64
frames, respectively 12.8 and 6.4 FPS. Continuous realtime player review,
subframe motion, full collision detection and engine playback were not performed.

| Stage | Decision | Reason |
| --- | --- | --- |
| Intent / rig | needs_review | Existing rig remains unqualified; no new rig test. |
| Source visibility | needs_review | Near hand clear; far hand mostly hidden. |
| Whole-body motion | needs_review | Lower arm pose, but far swing, lean and feet unresolved. |
| Surface contacts / temporal behavior | needs_review | Arm acceleration measured; no new foot/contact qualification. |
| Deformation / challenge poses | needs_review | Per-arm strain regressions; independent poses not tested. |
| Ending / loop | not_checked | Source interval preserved; no seam or ending qualification. |
| Export / engine | not_checked | Diagnostic NPZ and video only. |

Technical preservation checks pass; overall status remains `needs_review`, export
not approved. User rejection of the preceding stiff-arm baseline is preserved.
No acceptance of either new candidate is attributed to the user. Each folder's
hash manifest binds the reviewed artifacts to this record.

Reproduction, in a fresh output location after preserving existing artifacts:

```sh
.venv/bin/python experiments/salvage_walk_arm_swing.py
/Applications/Blender.app/Contents/MacOS/Blender --background --python experiments/render_salvage_walk_arm_swing.py
.venv/bin/python experiments/review_salvage_walk_arm_swing.py
.venv/bin/python experiments/salvage_walk_arm_clearance.py
/Applications/Blender.app/Contents/MacOS/Blender --background --python experiments/render_salvage_walk_arm_clearance.py
.venv/bin/python experiments/review_salvage_walk_arm_clearance.py
```

Next evidence: distinguish observed forward-only far-hand samples from complete
swing coverage, then test a phase-aware hidden-arm prior on a known walking
sequence. Couple shoulder placement and actual body clearance if the frozen
shoulders cannot support both relaxed carriage and source placement. Do not
solve the remaining conflict by repeatedly tightening a 2D centroid fit.
