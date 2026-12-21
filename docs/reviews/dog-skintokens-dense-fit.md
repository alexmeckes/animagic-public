# SkinTokens dog rig fitted to dense ActionMesh motion

2026-09-16. Completed as a diagnostic with failed fidelity gates. The user requested a skeletal version of the original
textured dog and explicitly selected SkinTokens for its skeleton. The original
dense morph animation remains the frozen reference.

A local 26-bone landmark/Blender-heat diagnostic binding was created before that
clarification, but no motion was fitted to it. It is preserved under
`experiments/out/dog_actionmesh/skeletal/` and marked superseded. It is not used
as input or skeleton conditioning for the SkinTokens run.

The selected experiment uses one unconditioned SkinTokens prediction from the
normalized original unrigged dog. This generates both joint hierarchy and skin
weights. Preserve raw prediction, native output and original-surface transfer;
no voxel postprocessing or quality-based resampling. Local fitting then optimizes
joint rotations and root translation against the saved dense trot, keeping the
predicted skeleton, bone lengths and static skin weights unchanged.

The first pod startup hit a proxy 404 on a read before submission; the pod was
stopped. A read-readiness retry was added, and the startup was retried without
consuming a model prediction. Actual prediction count and final GPU shutdown must
be recorded separately from this startup failure.

Experiment artifacts: `experiments/out/dog_actionmesh/skintokens/`.
The fit protocol freezes surface, paw trajectory, stride and opening-pose gates.
Skeletal approximation quality, native export parity, visual inspection and
user acceptance are separate; a skeleton's existence does not qualify a game rig.

Completed result: **diagnostic skeletal asset, fidelity gates failed**. The one
SkinTokens prediction produced 31 bones and weights on all vertices; its raw
four-influence original-surface transfer was used unchanged. No input skeleton,
voxel postprocess, weight repair or quality-based resampling was used. The pod is
confirmed **EXITED**. Cold Blender startup took 207 seconds, followed by slow
Python-library/model loading; the model's logged single-item run was about 26s.
The successful submission and retrieval took roughly 11 minutes overall.

The CPU fit used 3,000 unique surface samples, all 31 native frames, and a fixed
220-iteration LBFGS budget. Optimization took 2.72 seconds. It adjusts local joint
rotations and root translation while preserving hierarchy offsets, lengths and
weights. No child translation, bone scaling, temporal smoothing or morph residual
was used. Optimization was still reducing loss at its fixed budget, so remaining
error cannot be attributed solely to the generated skeleton or weights.

Compared with the dense reference:

- Surface RMS error: 1.60% of model height; p95: **3.30%**, above the 3% gate.
- Front-left paw center p95 error: **3.21%** of height, above the 3% gate.
- Paw forward/back ranges: **93.02–101.04%** of the dense reference; gate passed.
- Opening surface error: 8.29e-8 model units; gate passed.
- Global p95 edge log-strain: 0.1530 dense versus 0.1608 skeletal.

Codex inspected every native frame from both front-three-quarter views plus a
full-size comparison and joint overlay at frame 10. The recognizable trot and
original character are retained, but the front paws crumple in several tucked
poses. Keep the dense reference as the stronger surface result. This test does
not qualify other actions, joint limits, contact, collision or a seamless loop.

The actual Blender skin matches the local fit within 2.74e-7 units. Exported GLB
contains one skin, 31 joints, one animation and **zero morph targets**. Reimport
matches all native timestamps within 5.47e-7 units. Original texture pixels match
exactly. Native export validity does not waive the failed fidelity gates.

A validator initially counted Blender's imported joint-display Icosphere as a
second character mesh. It was corrected to exclude only objects explicitly used
as bone custom shapes; the actual GLB has one mesh. The initial log is retained.
A local artifact receipt suffix bug was repaired after download without a new
prediction. No completed fit was rerun or tuned to cross the gates.

Deliverables under `experiments/out/dog_actionmesh/skintokens/fit/`:

- `comparison.gif` / `.mp4`: dense reference left, actual skinned animation right;
  both front-three-quarter sides shown.
- `bone-overlay.gif`: the actual animated joint hierarchy shown through the mesh.
- `dog-skintokens-trot.glb` and `.blend`: bone-driven diagnostic animation.
- `protocol.json`, `metrics.json`, `visual-review.json`, `roundtrip.json` and
  hash-bound `workflow-review.json`: separate fitting, visual and export evidence.

Next diagnostic should distinguish local skin distortion from pose-fit error
using the same saved rig and motion, before changing weights or optimizer policy.
No production default or user acceptance is inferred from this test.

The subsequent [paw binding repair](dog-skintokens-paw-binding.md) identifies
wrong-leg influences in the right-front paw. A frozen-motion correction proves
the cause, then one same-budget refit reduces paw strain by 88.31%. Whole fidelity
gates still fail; the initial rig/motion and failed weight-only trajectory trial
remain preserved.
