# Salvage fall: conditioning and orientation audit

2026-09-11. Investigation of the rejected R-DMesh fall; **no new motion inference**.
The same character, rig, video and rejected output remain frozen. The pod was
resumed only to retrieve saved inputs/source files, then stopped after 30.96 seconds
(`conditioning_audit/pod_final.json`: `EXITED`). No model loading or setup ran.

## Findings

1. **The fall reaches the model input.** The exact remote matte contains 64 frames
   at 12.8 fps, spanning five seconds. Both the forward fall and prone finish remain
   visible after matting. The retrieved loader reads all 64 frames, center-crops,
   resizes to 256×256, and normalizes RGB. `test_drive.py` prepends the first frame,
   producing a 3×65×256×256 video tensor. No evidence of temporal truncation,
   reversed playback, blank conditioning or missing landing was found. The local
   tensor is a preprocessing replay, not a saved GPU/WAN latent tensor.

2. **There is a real, limited cropping defect.** The upstream center crop takes
   x=280…999 from the 1280×720 video. An outstretched hand crosses that boundary.
   At the worst frame (1.875 seconds), 0.949% of thresholded visible foreground is
   lost. Small area does not mean the hand is unimportant, but the whole-body fall
   remains legible; this does not establish the cause of the upright result.
   Foreground here means max RGB >24 on the exact matte, not anatomical segmentation.

3. **No demonstrated axis-conversion or wrong-asset bug.** Retrieved mesh bytes
   exactly match the neutral GLB. Executing the retrieved upstream import function
   bodies in local Blender reproduces the saved rig surface within 1.20e-7 world
   units in both nearest-surface directions. The existing raw remote-output audit
   independently preserves the neutral geometry and triangles. Center/scale
   normalization and its inverse add no meaningful coordinate error. This excludes
   an obvious import/export flip, not every possible learned orientation failure.

4. **Camera interpretation is implicit.** The source is 90° around from the declared
   front and elevated 30°. No camera parameters enter the reconstruction network.
   The released renderer's default camera looks from −Y, and a video-latent example
   names an `azi0` directory. Those are clues, **not proof** that the trained model
   requires front views. The full data-construction pipeline is not released in
   the pinned tree. Do not silently rotate the mesh on that assumption.

5. **Our wrapper bypasses starting-pose rectification.** It adds `--no_jump`, which
   fixes the initial-state latent to the static mesh encoding. Upstream's documented
   command leaves this correction enabled. Our wrapper cites a fox experiment as
   the reason for disabling it; this behavior has not been independently qualified
   for the deckhand's side-view fall. A matching first rendered frame does not prove
   that the network interprets the view in the same coordinate frame.

6. **Text and appearance have different roles.** The detailed fall prompt generated
   the source video, but `concept` is not passed as text guidance to R-DMesh. WAN
   feature extraction uses null text context here. The motion network receives mesh
   positions/faces, not its material texture. Tracking colors are present in video
   features and could be unfamiliar to the model; that remains untested. Merely
   recoloring the static mesh would not change this conditioning pathway.

## Prepared artifacts and validation

All paths below are under
`experiments/out/salvage_goofy_fall_rdmesh/conditioning_audit/`:

- `retrieval.json`: original remote paths and SHA-256 receipts.
- `matted.mp4`, `mesh_sent.glb`, `remote_*.py`: exact retrieved input evidence.
- `upstream/`: source from commit `467cb35a9f53f6d61a0b36a5aa4e171e4d40ad0f`.
  Retrieved loader/import code matches this commit; inference/export hashes match
  the previous run's remote source audit.
- `audit.json`, `crop_audit.json`, `imported_mesh.npz`: measured findings.
- `conditioning_tensor_replay.npz`: locally reproduced preprocessing tensor,
  including the duplicated first frame. No GPU latents are claimed.
- `model_input_preview.mp4`: re-encoded visualization of the original model crop.
- `crop_comparison.jpg`: current network crop versus a proposed fixed square crop.
- `square_framing_candidate.mp4`: 768×768 candidate using x=208…975 and 24 pixels
  of black padding above/below. Its fixed whole-clip framing contains the complete
  measured foreground union [231,40,954,704]. It preserves the source timing and
  motion relative to the camera. **No inference result exists for this candidate.**

Reproduce local checks with Blender running `experiments/audit_rdmesh_import.py`,
then `.venv/bin/python -m experiments.audit_rdmesh_conditioning`. The import helper
executes unchanged AST-extracted upstream function bodies without loading neural
dependencies. Local Blender is 5.1.1, versus remote bpy 4.4; retain that limitation.
No production defaults or candidate-review decisions were changed by this audit.

## Next bounded test

First test **starting-pose rectification enabled**, keeping the exact original
retrieved matte, mesh, seed 20260911 and all model settings unchanged. Pass the
already-matted file with matting disabled, and omit `--no_jump`. Save/review the raw
surface before any skeleton fit. Compare source action, torso pitch, both hands,
floor support, first-frame drift and the prone finish against the rejected raw
baseline. Failure to preserve the initial character is a regression, even if the
fall improves. This is a proposed test, not an executed run or a confirmed fix.

Do not combine the square framing candidate, natural-color source regeneration,
camera rotation and rectification in one first trial. Test framing separately;
it fixes demonstrated clipping but has not demonstrated motion improvement.
If rectification fails, investigate calibrated-view controls on the same character
before treating the default renderer's view as a hard input contract.

## Primary source references

- [Pinned inference entry point](https://github.com/Tencent-Hunyuan/R-DMesh/blob/467cb35a9f53f6d61a0b36a5aa4e171e4d40ad0f/test_drive.py): initial-state latent, mesh normalization and video-only conditioning.
- [Pinned video loader](https://github.com/Tencent-Hunyuan/R-DMesh/blob/467cb35a9f53f6d61a0b36a5aa4e171e4d40ad0f/utils/data_utils.py): frame selection, square crop and normalization.
- [Pinned WAN feature extraction](https://github.com/Tencent-Hunyuan/R-DMesh/blob/467cb35a9f53f6d61a0b36a5aa4e171e4d40ad0f/Wan2_2/wan/ti2v.py): `v2l_sample` and null text context.
- [Pinned usage documentation](https://github.com/Tencent-Hunyuan/R-DMesh/blob/467cb35a9f53f6d61a0b36a5aa4e171e4d40ad0f/README.md): default rectification and black-background guidance.
