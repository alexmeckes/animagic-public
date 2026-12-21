# Frozen hard-animation test: raccoon jump

**Outcome: partial motion-quality pass; complete pipeline/export pass.** The first
frozen run captures a recognizable crouch, airborne leap, landing and recovery on a
new action. Key poses remain coherent from source, opposite and front cameras, without
clip-specific motion changes. Ground-level and settled-ending checks fail, so this is
not evidence of production-ready generalization.

| Review item | Result |
|---|---|
| One generated clip, unchanged production source/settings | Pass |
| Crouch, leap, landing and recovery recognizability | Pass in sampled key-pose review |
| All four paws above the rest-floor clearance threshold | 9 frames, 1.875–2.250 seconds |
| Opposite/front views without gross whole-body collapse | Pass in sampled key poses; fine limb accuracy unverified |
| Exact two recovery steps | Not established; generation/visual criterion remains unverified |
| Ground contact | Fail relative to original rest floor; paw geometry reaches 3.92% of mesh diagonal below it |
| Stable final second | Fail; root drift and residual pose motion remain |
| GLB/BVH export integrity | Pass |

The final-second mean root speed is 4.98% of mesh diagonal per second. Maximum
vertex speed is 23.28%/second against the conservative 1% stillness threshold; even
subtracting root motion leaves 23.02%/second. These measurements do not identify
whether tracking, fitting or cleanup caused the residual motion. The following
camera previews track the horizontal root and can conceal common body drift.

The skeletal router reports 1.886 px median reprojection error (0.587% of character
height, below its 2% threshold). Its success does not override the quality failures.
Cleanup detects nine near-floor bone groups, not nine anatomical feet. For the
clearance diagnostic those groups are merged into four paws by their rest-position
quadrants. Clearance is measured against the original rest-floor height, which is
not independent evidence of the video's ground plane.

## Result files and timing

- `experiments/out/hard_jump/review/comparison.mp4`: generated action plus three
  reconstructed views, eight seconds at 24 fps, 1024×648. This is a one-shot preview.
- `experiments/out/hard_jump/deliverables/raccoon_jump.glb` and `raccoon_jump.bvh`:
  unchanged copies of the production exports.
- [hard-jump-results.json](hard-jump-results.json): compact protocol and measurements.
- `experiments/out/hard_jump/`: full protocol, source/code hashes, timing, review
  captures, reimport checks and motion diagnostics.

The run took 557.66 seconds including pod startup: video 37.4s, tracking 203.7s,
IK/refinement/cleanup 261.0s, skeletal export/preview 26.6s. The existing GPU pod was
stopped and verified `EXITED` before local review rendering. There was one generated
video and one production pipeline run; no motion-quality retuning or regeneration.

The GLB was reimported over all 192 keys at 24 fps. It retains 36 bones, 7,753
vertices, 7,986 triangles, one material and one animation, with finite positions.
Maximum round-trip position difference is 1.80e-6 world units. Actual key times span
1/24 through 8 seconds, matching the existing non-loop export convention. This
verifies file integrity, not physical correctness or game-engine integration.


This test uses a new generated action on the existing Hunyuan raccoon: crouch,
short forward jump, landing, two recovery steps, and a settled ending. It tests the
current production pipeline's generalization to a new motion. It is not a new
character-generalization test or a known-ground-truth reconstruction benchmark.

## Frozen protocol

Production source was pinned to commit `d720fe0` before generation. The run records
all 58 Animagic Python source hashes, the rig and rig-data hashes, the public settings,
the exact generation prompt and solver defaults in `experiments/out/hard_jump/protocol.json`.
The source hashes were checked again during the run. No production files or solver
weights were changed for this animation, and no candidate was selected from a batch.

The existing raccoon mesh and 36-bone rig were reused. The motion went through one
new eight-second [Omni image-to-video request](https://fal.ai/models/google/gemini-omni-flash/v1.1/image-to-video/api)
seeded with its tracking-textured side-high render, CoTracker on the existing A100
GPU, stabilized crop tracking, reseeding, the shared two-pass IK/refinement path,
foot-lock cleanup, routing, and skeletal export. Conditional stages follow the
production router. No perfect tracks, native pose initialization, SV4D views,
periodic fitting, or mirrored-limb completion were used.

The production solver retains its existing 300-iteration passes and regularization.
The earlier fox oracle finding did not establish safe replacement settings for noisy
tracks, so this run tests the current baseline rather than an unvalidated penalty
change. Query seed is zero; the Omni provider does not expose a seed through this
adapter, so this is frozen configuration, not a claim of deterministic generation.

The one-shot prompt requested completion by seven seconds and a settled final second.
Exactly one video was generated; the result was not regenerated after inspection.
The source clip contains a crouch, leap and landing, followed by recovery movement
and an apparently steady final second in the sampled source frames. Exact recovery
step count and physical contact timing remain visual judgments, not ground truth.

## Review

The comparison places the generated source beside the reconstructed source view,
opposite view and front view. Opposite/front review lenses are widened by 20% to
leave room for the motion; cameras follow horizontal root travel. These review
settings do not modify the animation. The source-camera pipeline preview is unchanged.
The video is a one-shot and is not cropped into a gait loop.

The source video has no ground-truth 3D motion. Reprojection, inferred foot contact,
geometry relative to a rest floor, and settled-ending measurements are internal
checks. They cannot establish faithful hidden-leg recovery or physically correct
landing on their own. The final quality assessment must use the multi-angle review.

## Reproduce

Run from `/path/to/animagic`, which contains the assets and credentials:

```sh
.venv/bin/python experiments/exp_hard_jump.py
.venv/bin/python experiments/render_hard_jump.py
.venv/bin/python experiments/check_hard_jump.py
```

The runner saves its protocol before starting and checks it when resuming. Completed
output is reused; it does not submit another generation after completion. It only
resumes the existing pod and stops it in a `finally` block. Large artifacts remain
local under `experiments/out/hard_jump/` and the new concept's `runs/` directory.

## What this changes

This gives a more useful generalization signal than further polishing the known
fox walk. The pipeline transfers the coarse action to a new motion without specific
fixes, but contact and stopping are repeatable weaknesses. Preserve this first result
as a first-run regression benchmark. A general solver or cleanup change should be checked against
this jump, the earlier walk/stop clip, and the native Walk/Run/biped cases before being
promoted. Do not tune this clip until the first-run failures are recorded and reviewed.
