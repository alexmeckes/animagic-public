# Boar walk: ActionMesh video + original mesh A/B

Status: **promising diagnostic branch; not promoted as the default boar walk.** On the same 31 masked source frames, ActionMesh's video+3D mode produced motion directly on the textured original boar's 2,295 vertices and 2,604 faces. It improved source-view silhouette fit substantially, and the result remained coherent in six opposite-view samples. A fixed 28-bone SkinTokens fit retained most of the source-view gain and exported as a real skeletal GLB that passed Blender and Godot import checks. Hoof deformation in the raw dense motion, fit error in distal regions, and ground contact remain open.

The [three-column AI source / baseline rig / mesh-input rig Godot preview](../media/boar-source-vs-rig-ab.mp4)
is checked into the repository. Full-resolution measurements and the diagnostic
GLB remain in the local, ignored experiment output directory.

## Controlled inputs and implementation

- Input: existing `experiments/out/boar_walk/source.mp4` (121 frames at 24 fps), its same 31 alpha-masked ActionMesh frames at 6 fps, `original-boar.glb`, and the already generated SkinTokens rig. Seed 44. Frozen comparison: `dense/candidate.npz` from the prior video-only ActionMesh inference and original-mesh correspondence transfer. Input SHA-256 values are in `actionmesh_mesh_input_ab/protocol.json`.
- Mode: upstream `ActionMeshPipelineWithMeshInput` using cached ActionMesh weights on the existing A100. The remote source tree lacked Git metadata, so `run-record.json` records SHA-256 for `pipeline.py`, `pipeline_with_3d.py`, and `mesh_processor.py` instead of claiming a commit. No upstream model code or weights were changed.
- The mesh-input mode needed two PyTorch3D point-cloud operations absent from the saved Python 3.12/Torch 2.8 ActionMesh environment. An isolated pure-Torch compatibility implementation was loaded only for this run. Before inference, its farthest-point sample indices matched the cached real PyTorch3D stable implementation **exactly** in six fixed/random-start synthetic cases, including 8,192-point sampling; masked gather also passed. The receipt is `sampler-validation.json`. This supports the compatibility choice for this experiment; it is not proof of equivalence for every input or PyTorch3D version.
- One actual mesh-input inference ran to completion. The worker took 283.52 seconds; the successful A100 resume/infer/retrieve/stop session took 383.63 seconds. All seven bounded startup/inference sessions, including earlier preflight failures and the final run, totaled 1,032.85 seconds. At the pod-reported $1.59/hour these are approximately $0.17 and $0.46 respectively, not billing receipts. Every `gpu-stop*.json` reports `EXITED`, and a final read of the pod confirmed `EXITED`. No model/video generation or SkinTokens inference was repeated.

## Same-source A/B

| Measurement | Frozen video-only + transfer | Video + original mesh |
| --- | ---: | ---: |
| Dense silhouette IoU, all 31 frames | 0.795 | **0.919** |
| Dense silhouette IoU, walking frames 6–30 | 0.763 | **0.909** |
| Raw all-edge length ratio p99 | 1.276 | 1.377 |
| Raw rear lower-leg edge ratio p99 | 1.347 | 1.609 |
| Raw largest edge ratio | 2.97 | **9.74** |
| SkinTokens-fitted silhouette IoU, all frames | 0.797 | **0.915** |
| SkinTokens-fitted silhouette IoU, walking frames 6–30 | 0.766 | **0.904** |
| Fit-to-own-dense-target surface p95 / body height | 2.28% | 2.67% |
| Fitted vertex second difference p95 / body height | 7.88% | 8.36% |
| Fitted all-edge ratio p99 | 1.204 | 1.205 |

The IoU uses one frozen orthographic source camera, the source alpha masks, and no per-frame alignment. It measures 2D agreement with generated video, not hidden-side accuracy. Raw video+mesh motion is **not** automatically the better deforming surface: lower-leg stretch worsened, with a few severe hoof-area outliers. The same fixed SkinTokens skeleton and weights constrained these during fit: native fitted four-hoof patch p99 edge ratios were 1.044–1.079 (baseline 1.023–1.070). Native fit-to-own-target hoof p95 errors were roughly 2.5–2.9% body height; baseline was roughly 1.2–2.4%. These cross-target fit residuals are diagnostic of how much the fixed rig discarded, not a direct source-motion quality score.

The native mode preserved exactly the original face indices, UV-bearing textured mesh, and opening rest pose. The generic fit passed opening registration and duplicated-seam trajectory checks. Six selected source/opposite textured frames were reviewed; the opposite side showed a recognizable four-leg walk rather than a collapsed or duplicated limb. The 24 fps three-column game-engine preview shows the AI source next to both rigged exports at synchronized times. The two engine columns share the **same** Godot camera and crop; the AI source is separately framed for readability. The preview does not show a measured floor or prove planted hooves.

## Skeletal delivery verification

- Distinct diagnostic asset: `experiments/out/boar_walk/boar-walk-mesh-input-diagnostic.glb` (original textured mesh, one skin, 28 animated bone nodes, one five-second animation, no morph targets). The previous `boar-walk-rigged.glb` was not changed.
- Native Blender skin evaluated against the fitted vertices with maximum error 2.10e-7. Reimporting the exported GLB into Blender and evaluating 601 samples at 120 fps yielded maximum error 8.94e-6. Both are below the 1e-4 parity gate.
- Godot 4.7 imported both baseline and diagnostic GLBs. Its imported skeleton transforms and skin weights were evaluated at the same 601 samples at 120 fps: max vertex error against Blender reference was 3.16e-5 for baseline and 3.15e-5 for mesh-input. Both actual GLBs were also rendered for 121 frames at 24 fps from the same Godot project, camera, and scale. The first render attempt used no `project.godot` and captured the project manager; it was discarded and is not counted as playback evidence.
- Inspection: `actionmesh_mesh_input_ab/preview-triptych.mp4`, `preview-triptych-contact-sheet.jpg`, `fitted-two-views-comparison.jpg`, `fit-source-silhouette-comparison.jpg`, `fit-comparison.json`, `metrics.json`, `delivery/roundtrip.json`, and `godot-parity/parity.json`.

## Decision

The video+mesh mode can replace the **correspondence transfer step** for this boar because it returned animated vertices directly in the original mesh indexing with exact opening registration. It did not replace SkinTokens rigging/fit, and a higher silhouette score did not eliminate raw hoof distortions. Keep the existing delivered walk selected while this remains a diagnostic branch. The next acceptance gate is a same-scale full-clip review of hoof trajectories and a measured ground/contact test, followed by a held-out animal/action A/B before making mesh-input the default workflow route. A true loop check is also separate; this export is a five-second one-shot.
