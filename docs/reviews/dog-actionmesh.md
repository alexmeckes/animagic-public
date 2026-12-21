# Fresh dog / brisk trot / ActionMesh transfer test

2026-09-16. Complete as a promising diagnostic first pass; user visual acceptance
is pending. The user called the raccoon paw/ankle result “pretty good” and asked
for a new animal model and animation. This case uses a fresh low-poly beagle
performing a brisk in-place trot.

One new Hunyuan3D v3 model and one Kling3 pro source video were generated via fal.
Local cached BRIA masks retain the original image coordinates. One ActionMesh GPU
inference used the same raccoon settings: seed 44, 100 spatial steps, 30 temporal
steps, bf16, and 31 frames at 8 fps. The recovered motion was transferred onto the
original dog using the unchanged shared dense patch/edge functions. No new
SkinTokens, SAM, rigging, dog-specific paw correction or temporal smoothing ran.

The generated model was uniformly normalized to the raccoon reference height so
existing graph distances had the same relative scale. Its 40,000 triangles,
23,554 authoring vertices, original UVs and texture were retained. The positional
weld has 20,002 controls in one connected component, with no boundary or
nonmanifold edges. This connectivity is cleaner than the raccoon reference;
it does not establish animated deformation quality.

Codex estimated and visually reviewed 34 target anatomical points. Source points
were initialized by matching bounding boxes and reviewed in four calibrated views;
no individual source-point edits were needed. This registration review remains a
manual step, not a demonstrated fully automatic correspondence system.

All selected source frames and masks were reviewed. The five-second source has a
brief neutral lead-in followed by a sustained trot; the GPU input covers 0–3.75s.
All 31 candidate frames were inspected from both sides. The original dog retains
its identity and a recognizable trot without major body collapse. Some paw angles
remain uneven, and a tail-tip kink at frame 27 survives from the raw recovery.
Opposite-side renders are inferred geometry, not independent source observations.

The dense reconstruction reduces p95 edge log-strain by **43.96%** relative to the
unconstrained transferred field while retaining **99.02–100.29%** of each paw's
forward/back range. Opening-pose and rigid-control errors are below 1e-6. These
four bounded technical gates pass; they do not measure source accuracy, contact,
local ankle acceptance or a seamless loop. Minimum Z is -0.01705 in normalized
units, and no floor/support qualification has been performed.

The exported GLB contains 31 morph targets and no skeleton. Original face indices,
UVs and embedded texture pixels are checked against the generated asset. Blender
reimport matches all native timestamps within 2.04e-7 units (threshold 1e-4).
No target-engine playback or subframe deformation acceptance was performed.

An initial export attempt failed a vertex-count assertion because the normalized
intermediate GLB split vertices on round-trip. The final renderer imports the
original generated GLB and applies the recorded normalization, preserving its
layout. The failed script/log are saved; no inference or motion fit was rerun.
A preflight JSON serialization error and a local mask-environment import error
were also repaired without regenerating assets.

The existing A100 runtime reused cached weights offline, without reinstalling
packages. Cold FUSE-backed Python imports still took about 390 seconds, model
loading 230 seconds, inference 269 seconds, and local dense transfer 6.39 seconds.
The GPU was stopped after download and confirmed **EXITED**. Startup latency is
recorded separately; it has not been solved by this test.

This is a new-character workflow test, not a controlled one-variable ablation:
character, action, video provider/appearance and anatomical registration differ
from the raccoon. It supports further testing of this path without establishing
arbitrary-animal generalization or changing production defaults. The prior
raccoon paw/ankle gate failures remain failures despite positive visual feedback.

Artifacts are under `experiments/out/dog_actionmesh/`:

- `comparison.gif`, `comparison.mp4`, `comparison-half-speed.mp4`: source, raw
  ActionMesh and original-mesh transfer; both recovered sides. The same source
  repeats in both rows. GIF repetition is for inspection, not an accepted loop.
- `dense/dog-dense-transfer.glb` and `.blend`: original textured dog with morph
  animation; `candidate.npz` and `unconstrained.npz` retain both fit variants.
- `workflow-review.json`, `delivery-check.json`, `final-visual-review.json`,
  `dense/metrics.json` and `dense/roundtrip.json`: hash-bound evidence and limits.
- Source/generation provenance, masks, raw recovery, registration views, GPU logs,
  failed export attempt and shutdown evidence are preserved alongside the result.

Original generated asset: `assets/gen/dog_actionmesh/dog.glb`.

Camera-only follow-up: `dense/threequarter.gif` and `.mp4` show the unchanged
saved animation from a closer front three-quarter view (31 frames at 8 fps).
`dense/threequarter/camera-review.json` binds the source and presentation hashes.
Codex checked framing at frames 0, 5, 10, 15, 20, 27 and 30. This adds a clearer
view of leg separation without a new inference, fit or quality acceptance.

The user then selected SkinTokens for a skeletal version. See the
[separate skeletal conversion](dog-skintokens-dense-fit.md): one new generated
skeleton/skin fitted to this unchanged dense reference. Its export is valid but
surface/front-paw fidelity gates fail. This dense candidate remains unchanged.
