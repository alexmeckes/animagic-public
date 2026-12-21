# Fresh raccoon: full real pipeline

September 9, 2026. Working repository: `/path/to/animagic`.

## Result

A newly generated, initially unrigged Hunyuan raccoon completed the real pipeline:
model creation → mesh preparation → SkinTokens rigging → tracking renders → Omni video
generation → CoTracker tracking/crop/reseeding → IK/refinement/cleanup → routing → skeletal
GLB and BVH export. No mock provider or pre-existing animation was used.

The exported motion visibly walks, stops, and turns its head. **Pipeline completion passes;
motion quality remains partial.** The unseen front view exposes exaggerated neck/shoulder
twisting during the head turn and awkward foot placement. A low reprojection error does
not establish believable movement from every angle. This generated clip has no 3D ground
truth, unlike the preceding [native-animation diagnostic](shared-validation.md).

## Asset and run

The selected generator was [Hunyuan3D v3 via fal](https://fal.ai/models/fal-ai/hunyuan3d-v3/text-to-3d/api).
The original mesh contains 39,956 triangles, one material, a packed 4K texture, and no skin
or animation. Preparation targeted 5,000 vertices; the current decimator does not strictly
hit that budget. The actual prepared/exported asset has **7,753 vertices and 7,986 triangles**.
Source files are retained alongside the reduced mesh.

SkinTokens generated 36 bones with zero unweighted vertices. Prepared rest geometry is
preserved within 3.12e-7 world units. The character faces -Y with Z up. This is an AI-generated
surface with automatic decimation and skinning; authored deformation topology and extreme
pose readiness have not been established.

The eight-second concept requests five seconds of walking, then stopping and looking around.
The video uses the tracking-textured `side_high` render as its first frame, with the real
[Omni image-to-video endpoint](https://fal.ai/models/google/gemini-omni-flash/v1.1/image-to-video/api).
Tracking followed 2,500 initial points and 1,498 reseeded points over 192 frames at 24 fps.
All normal skeletal stages ran with the shared refinement policy and foot-lock cleanup.
The optional second view and R-DMesh prior were disabled; the router selected skeletal
output, so the conditional vertex-cache fallback was not needed.

The routing score is 0.502% of character height against a 2% threshold. Cleanup's median
reprojection is 1.746 pixels and inferred foot slide is 0.0546% of mesh diagonal per frame.
The reported nine "feet" are near-floor bone groups, not nine physical feet. These are
internal fit/contact measures, not ground-truth motion accuracy or a visual quality pass.

## Evidence and files

Local files under `experiments/out/fresh_raccoon/`:

- `review/comparison.mp4`: generated video, recovered source view, and unseen front view.
  The front camera is widened 20% to include the animated head turn. Review changes framing
  only; it does not change the animation.
- `deliverables/raccoon_walk.glb`, `raccoon_walk.bvh`, and `raccoon_walk.mp4`.
- `source_review/`: neutral images, source `.blend`, and mesh/texture inspection.
- `review/reimport_checks.json`: actual exported GLB reimported and baked over all 192 frames.

The GLB retains all 36 bones, 7,986 triangles, its embedded texture, and one animation.
All baked positions are finite. Maximum round-trip position difference is 2.21e-6 world
units. This verifies Blender round-trip integrity; no game-engine import was performed.
Compact provenance, hashes and measurements: [fresh-raccoon-results.json](fresh-raccoon-results.json).
Large assets remain local and git-ignored.

## Timing and continuation

The concept run took approximately 6.2 minutes: video 45s, tracking 177s, solve/cleanup 137s,
skeletal export/preview 13s. Rigging took a separate 936s, dominated by cold library loading
from the resumed pod's persistent storage. That delay is operational startup overhead,
not evidence that skeleton inference itself needs fifteen minutes. The existing A100 pod
was resumed at a reported $1.59/hour and verified **EXITED** after export; its volume remains.

Reproduce with the saved generated asset, configured credentials and existing pod:

```sh
.venv/bin/animagic runpod up
.venv/bin/python experiments/exp_fresh_raccoon.py prepare
.venv/bin/python experiments/exp_fresh_raccoon.py concept
.venv/bin/python experiments/render_fresh_raccoon.py
```

Stages reuse cached outputs; this does not submit another model-generation request. The
concept runner stops the pod in a `finally` block. Both runners were executed successfully,
and the exported file was inspected and reimported.

Next motion work should use this complete run alongside the native-animation test set:
inspect head/neck rotation and occluded-foot placement, ablate refinement on the same cached
tracks, and judge candidates from the source and unseen cameras. Separately, place the GPU
Python environments in the container image or cache them on faster local storage to address
the measured cold-start delay.
