# Independent human-body recovery preflight

2026-09-13. Codex agent review; no user acceptance implied.

## Intent and provenance

Test the motion-first direction on the existing Salvage natural fall without
conditioning inference on its rig. This is the novel-motion video route.
GVHMR's official hosted demo returned HTTP 502 on two checks; no GVHMR inference
ran. Required registered SMPL/SMPL-X body assets were not found locally.

The executed fallback was `fal-ai/sam-3/3d-body`: **independent single-image human
body recovery**, not a temporal or world-grounded motion estimator. Inputs were
native source frames 0 and 53 (24 FPS) from `salvage_goofy_fall/reference.mp4`,
plus frame 0 of the known Soldier Run render. The human control supports this
experiment; it does not replace the user's character or constitute fall truth.

No target rig, skin weights, reference-pose blend, MoCapAnything, SkinTokens,
RunPod or new video generation was used. Fal ran the inference. Blender 5.1.1
imported and rendered returned geometry with neutral material and standard glTF
axes. Cameras independently frame each pose; these are body inspections, not
calibrated source overlays or evidence of world placement.

## Controlled trial and result

Three initial requests tested automatic detection and body reconstruction. The
Soldier returned one body. Both Salvage frames returned **No humans detected**.
A separate two-request follow-up bypassed detection using binary character
silhouettes from the same source images. Those requests each returned one body.
The masks use the largest filled saturated-color contour, visually inspected;
this is a diagnostic for this colored character, not a general segmentation step.
Raw failures, request IDs, arguments, masks and results are preserved.

| Case | Result | Agent visual assessment |
| --- | --- | --- |
| Soldier control | One finite body | Running pose is recognizable; one-frame qualitative control only. |
| Salvage opening, automatic detection | Provider error | No humans detected. |
| Salvage landing, automatic detection | Provider error | No humans detected. |
| Salvage opening, supplied mask | One finite body | Source-side view appears upright, but orthogonal inspection exposes severe depth lean. Reject for downstream motion use. |
| Salvage landing, supplied mask | One finite body | Broad forward reach/prone pose recovered. Hidden legs, body shape and contacts remain unqualified. |

The opening shoulder-midpoint to hip-midpoint vector is 4.20 degrees from vertical
in the camera plane but **43.67 degrees from camera-up in 3D**. This is not a
measured world-space lean error: source camera elevation/world-up are uncalibrated.
It exposes unresolved camera/body-depth ambiguity that the source-side view hides.
An axis audit matches all 70 returned GLB keypoint marker centers to raw camera
keypoints using `[1,-1,-1]` and a single translation, with maximum residual below
0.000055 model units across all three outputs. The extra tilt was not introduced
by the diagnostic renderer or a target-rig retarget.

Stopped after **five submitted requests**. No sequence expansion, smoothing,
first-step reconstruction or target transfer followed the failed opening. The
API quote was $0.02 per unit; actual billed units/receipt were not verified.

## Evidence and decisions

Artifacts: `experiments/out/independent_human_recovery/`:

- `protocol.json`, `backend-preflight.json`, `mask-followup.json`, `pricing.json`;
- each case's immutable input, request, raw result/error and returned `model.glb`;
- `pose-comparison.jpg`: source / camera-side body / orthogonal body;
- `metrics.json`, `render-audit.json`, `review.json`, including artifact hashes;
- per-case `inspection.blend`, `source.png`, `side.png`.

Reproduce cached retrieval using `.venv/bin/python experiments/independent_human_recovery.py run`;
pass `fall_000_masked fall_053_masked` to retrieve the mask follow-up. Existing
request IDs are reused. For geometry review run Blender in background with
`experiments/render_independent_human_recovery.py -- control_000 fall_000_masked fall_053_masked`.

Technical execution: three finite body results and two retained detector errors.
Visual/action decision: **rejected for fall animation use**. Detection bypass is
successful, but pose/world-orientation ambiguity remains. Whole-body motion,
temporal/contact behavior, ending, skin, export roundtrip and target-engine
playback are **not checked**. No production defaults changed; previous rejected
candidates remain rejected. No generalization or full independent video-recovery
success is claimed.

## Learning and next evidence

Independent human-body inference is useful for separating failures, but it does
not automatically eliminate tilt on exaggerated character proportions. Detection,
camera/world orientation, human pose, target adaptation and skin remain separate
layers. A source-view match alone cannot approve hidden-depth pose.

Next test should use actual **temporal human-motion recovery with explicit
camera/world orientation**, first on a known human motion control and then the
unchanged Salvage clip. GVHMR remains a candidate pending an available endpoint
or a local setup with registered body-model assets. This single-image fallback
neither validates nor rules out that temporal route. Do not manufacture a fall
animation by smoothing these rejected keyframes.
