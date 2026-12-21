# Raccoon ActionMesh video-only baseline

2026-09-15. **Completed raw reconstruction. Promising action recovery, but visible paw
deformation prevents game-animation acceptance.**

The user selected ActionMesh after rejecting the quality of the MoCapAnything
baseline. This is novel-motion video reconstruction for the same nonhuman
raccoon walk. The bounded question is whether raw surface reconstruction follows
the source more convincingly before any rig fitting or smoothing.

## Frozen test

- Upstream ActionMesh `d5c01f5045df55819e337369c9617f603c667e00`, TripoSG
  `fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c`.
- Same saved tracking-colored video and BRIA masks. Frames 0,3,...90: 31 samples
  at 8 fps, source timestamps 0–3.75 seconds. This is a truncated one-shot,
  not a loop and not the full eight-second original action.
- One default-quality inference, seed 44, stage 0 = 100 steps, stage 1 = 30.
  No parameter sweep or motion cleanup. The two temporal windows are model
  internals, not independent motion trials.
- Dedicated A100 80GB, separate environment. No SAM or SkinTokens inference.
- Video-only mode generates a new mesh with fixed topology and vertex motion.
  It does **not** animate the original raccoon rig or produce bone rotations.
- Raw two-angle review before considering original-mesh transfer. That transfer,
  contact solving, skeleton extraction and engine playback remain separate work.

The input sheet was inspected for full-body coverage and consistent subject.
Near-side limb motion is visible; hidden-side geometry and motion remain model
inferences. Tracking colors and stylized proportions are out-of-domain risks.
There is no multi-camera evidence or 3D ground truth. This single case cannot
establish generalization or prove a quality gain over MoCapAnything.

## Reproduction and evidence

Local artifacts: `experiments/out/raccoon_actionmesh/`.
`protocol.json` pins source-frame hashes, exact revisions and scope.
`setup_actionmesh_gpu.sh`, `run_actionmesh_gpu.py` and `dispatch_actionmesh.py`
install, run, retrieve output and stop the task-resumed GPU. Setup failures are
preserved under numbered `setup-attempt*/` folders. They are environment failures,
not generated-motion candidates.

Setup attempt 1 failed on archive ownership restoration on the persistent volume;
`--no-same-owner --no-same-permissions` resolves that. Attempt 2 failed because
pip's isolated `diso` build could not import the installed PyTorch. Install `diso`
with `--no-build-isolation` after wheel/ninja prerequisites. The inputs and model
configuration are unchanged. Neither failure reached model inference.

`render_raccoon_actionmesh.py` retains upstream export coordinates `(-Z,X,Y)` and
native timing. Camera selection changes inspection only. `package_raccoon_actionmesh.py`
places a fixed-crop source beside two recovered views, at normal and half speed.
`validate_raccoon_actionmesh.py` checks all native frames after GLB reimport;
`audit_raccoon_actionmesh.py` records descriptive surface diagnostics and hashes.

## Stage decisions

- Source: agent reviewed input sheet; suitable for this bounded test, with
  single-view and tracking-color limitations.
- Raw reconstruction: executed successfully. Agent reviewed both side views at
  all 31 samples; recognizable walking motion, but front feet stretch/web and
  tail shape varies. Surface quality rejected for production, retained for inspection.
- Original-rig motion, skin, contacts, loop, engine and generalization: not checked.
- User feedback after the comparison: “thats not bad!” This is positive feedback
  on the raw recovery, not approval of original-rig transfer or production use.
  Existing rejected MoCapAnything candidates stay rejected.
- Shared pipeline defaults: unchanged.

## Result and delivery

The A100 recovered 31 frames with 20,002 vertices and 40,000 triangles in
257.8 seconds, after 222.3 seconds of model download/loading. Peak allocated GPU
memory was 20.3 GB (decimal). Setup/install time is separate. The GPU was stopped
and its `EXITED` status confirmed in `gpu-confirmed.json`.

Every frame is finite and shares topology, with no triangles below the recorded
near-zero area threshold. Those checks do not establish anatomy quality: the
visible forepaws become thin, stretched/webbed around frames 17–19 and 28–30;
the tail flattens and its tip becomes squared around frames 16–18. Both side
views were inspected in complete frame-sequence sheets. This is frame inspection,
not a claim of independently watched real-time playback. Native 8 fps also
introduces sampling-related stepping. No interpolation or repair hides it.

Blender GLB reimport reproduces all 31 native timestamps with maximum vertex
error 2.98e-8 in model units (threshold 1e-4). Therefore the visible shape errors
are present in the raw recovery rather than introduced by the morph export.
This does not validate target-engine playback or bone animation.

`workflow-review.json` binds the decisions to source, raw arrays, comparisons
and GLB hashes. `model-revisions.json` retains Hugging Face checkpoint commit/etag
metadata. Review media: `comparison.mp4`, `comparison-half-speed.mp4`,
`comparison.gif`; inspectable morph asset: `raccoon-actionmesh.glb` and `.blend`.
The GIF repeats only for review: the action is not loop-ready.

The next bounded hypothesis, if pursuing this route, is existing-mesh mode using
the original raccoon geometry. That separates TripoSG-generated anatomy from
ActionMesh motion deformation. It could improve shape preservation, but has not
run and cannot yet be claimed to solve jitter, contacts or skeletal delivery.

## Direction update: follow the SAM recovery-to-rig separation

The user asked to follow the successful SAM approach. In that workflow SAM
provided semantically labeled human 3D landmarks; our explicit mapping and
geometric decoder transferred their directions to the unchanged Salvage rig,
retaining target bone lengths and skin weights. Cleanup and engine validation
followed the raw transfer. No fresh SkinTokens pass was required.

For ActionMesh, prefer testing the same separation on the **saved recovery**:
recovered surface → anatomy-aware region/landmark correspondence → constrained
motion fit on the original raccoon skeleton → original skin and mesh → bounded
temporal/contact cleanup and export checks. ActionMesh does not supply SAM's
labeled joints, so correspondence and skeletal fitting are the missing work.
They must be measured, not assumed solved by consistent vertex indices.

Freeze this 31-frame surface result and original rig. Establish a fixed semantic
mapping on the recovered reference shape; validate all four leg identities,
body orientation and tail before using its persistent vertex tracks. Fit the
existing skeleton with fixed target bone lengths, and treat collapsed paw
regions as uncertain observations rather than anatomy to reproduce. Compare
source, raw surface and original-rig result in both side views. Preserve motion
amplitude and timing; check reconstruction residuals, twists and feet before
smoothing. Existing-mesh mode remains a separate fallback experiment, not a
prerequisite GPU rerun and not equivalent to skeletal transfer.

This direction is recorded; no skeletal transfer has run yet.

## First original-rig transfer completed

The [Sol landmark transfer trial](raccoon-actionmesh-landmarks.md) now implements
the recovery-to-rig direction on this frozen result. It produces actual skeletal
animation on the original mesh and passes native-pose Godot import fidelity.
Paw deformation and support remain unresolved; this is a diagnostic candidate,
not production acceptance or a shared default.

The [material-transfer comparison](raccoon-actionmesh-materials.md) now also
shows the same raw ActionMesh geometry and motion with the original raccoon
appearance baked onto new UVs. This remains morph animation, separate from the
original-rig transfer; facial texture registration and raw motion defects remain.

The [dense original-mesh hybrid](raccoon-actionmesh-dense.md) now provides a third
comparison: original topology/UV/material animated from dense ActionMesh surface
motion with shape constraints. It avoids the sparse skeleton step; paw/tail and
contact quality remain unresolved, and it is delivered as morph animation.
