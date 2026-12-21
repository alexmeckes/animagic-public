# Textured ActionMesh raccoon

2026-09-16. The original raccoon's material and sampled base-color texture are now
applied to the **recovered ActionMesh surface**, preserving all 31 native animation
poses. This is a separate morph-animation asset, not the original-rig transfer.

The original and recovered meshes have different shapes and topology. A temporary
copy of the original rest mesh was aligned to the reviewed Sol source landmarks
using a thin-plate RBF. The donor retains its original UVs. Nearest-triangle
sampling of that donor's 4096px texture was baked into a new 2048px UV atlas on
the recovered surface, with bilinear sampling and 12-pixel padding. Original
material scalar properties were retained. The donor deformation is only a
texture-registration aid; neither original character nor recovered motion changed.

The atlas has 37.4% occupied texels before padding. Nearest-donor distances are
0.0346 median, 0.0872 p95 and 0.1277 maximum in source units. Registration remains
approximate: mask/eye boundaries and ear markings distort where shapes differ.
The face mask, dark paws, torso coloring and tail rings transfer recognizably.
Paw collapse and tail-shape changes from ActionMesh remain, particularly around
2.1–2.4 and 3.4–3.75 seconds. This material experiment does not approve that motion.
Codex inspected both sides of all 31 frames as image sequences.

Validation: every stored shape-key coordinate is exactly equal to the frozen raw
ActionMesh arrays. Blender reimport of the textured GLB matches all native poses
with maximum error 2.98e-8. The GLB contains UVs, 31 morph targets, one embedded
texture and no skeletal skin. Embedded texture pixels exactly match the saved
atlas. Actual game-engine material rendering, contacts and loop acceptance were
not checked. Playback is native 8 fps; the repeating GIF is for inspection only.

Outputs in `experiments/out/raccoon_actionmesh_materials/` include
`raccoon-actionmesh-textured.blend`, `.glb`, `raccoon-albedo.png`, two-view
`comparison.mp4`, half-speed video and GIF. Columns are blue ActionMesh,
textured ActionMesh and the previous original-rig transfer. The first two columns
share exact geometry, motion, cameras and framing. The third is a different mesh
and skeletal transfer, included for reference.

Reproduction: temporary donor alignment is recorded in `protocol.json` and
`donor-warped.npy`; `texture_actionmesh_surface.py` bakes/export materials;
`render_actionmesh_materials.py`, `validate_actionmesh_materials.py` and
`package_actionmesh_materials.py` produce evidence. The first bake attempt crashed
because an edit-mode transition invalidated a cached UV-layer reference; reacquiring
the UV layer fixed it. That log is retained. No new video, model inference or
cloud GPU service was used. Hash-bound agent review is in `workflow-review.json`.
