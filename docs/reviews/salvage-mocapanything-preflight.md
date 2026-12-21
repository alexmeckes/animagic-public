# MoCapAnything preflight: image precision and custom-rig offsets

The official-example check exposed two problems in our first deckhand integration:
**incorrect image features on the MPS half-precision path** and **global joint
positions supplied where the rotation model expects local offsets**. Correcting
them substantially improves the official example and the deckhand. The deckhand
now exhibits the fall in predicted joint positions, but its rotations still
misplace limbs. It remains rejected for animation delivery.

## Scope and provenance

Novel-motion video reconstruction on the same saved Salvage deckhand and five-second
AI fall. The official hamster rolling example is an integration control, not a
replacement target or donor animation. No new source video, rig, SkinTokens,
R-DMesh, SV4D, fal or remote GPU job. Everything ran locally using the previously
pinned MoCapAnything checkpoint and isolated environment.

The [first trial](salvage-fall-mocapanything.md) and its artifacts are preserved
under `experiments/out/salvage_mocapanything/`. The corrected deckhand lives under
`experiments/out/salvage_mocapanything_corrected/`. Official controls are in the
first directory's `official/` subdirectory; corrected official outputs are in
`official/fp32/`. Hashes and decisions are bound in the corrected directory's
`workflow_review.json`.

The dataset is `kehong/MoCapAnythingV2-data-sample`, pinned to
`914fc52070b2e8169e118609dbe1c61be386372d`. Only the selected hamster example,
reference/pose/BVH caches, shared metadata and expected-result clip were fetched.
BRIA is pinned to `2ceba5a5efaec153162aedea169f76caf9b46cf8`.
The upstream code and motion/DINO/T5 model revisions remain those of the first
trial. This tests the released reimplementation, not reproduction of the paper's
full benchmark numbers.

## Controlled sequence and findings

1. **Supplied reference tensors.** Sixteen repeats of the official reference
   feature tensor, paired with its supplied rig/pose metadata, give a mean
   normalized position error of 0.07084. CPU and MPS motion predictions agree:
   maximum position difference `6.59e-7`, rotation-6D difference `1.25e-6`.
   This isolates the motion network from image encoding and our custom adapter.
2. **Actual official video.** Running its 109 frames through upstream BRIA,
   crop/pad/composite and DINO steps reproduces the collapse with half precision.
   The fresh first-frame features have cosine similarity only **0.2367** to the
   supplied reference. The image looks correct, so inspect the feature tensor.
3. **Precision control.** On the same processed first image, CPU float32 versus
   the saved MPS float16 path gives cosine **0.2349**, mean absolute difference
   **1.4133**. CPU float32 versus MPS float32 gives cosine **1.0**, mean difference
   **8.86e-6**, maximum **0.000152**. MPS float32 versus the supplied feature is
   **0.9960** cosine; the source MP4 is compressed, so exact feature identity is
   not expected. The downloaded DINO weights have the same SHA-256 as TripoSG's
   image encoder; a separate image-encoder checkpoint is not needed.
4. **Full-precision official rerun.** Keeping the motion network, rig and
   preprocessing algorithm fixed, float32 DINO recovers the broad crouch, rise,
   roll and return sequence. Errors remain, especially through the tight roll.
5. **Adapter audit.** Upstream `BVHReader` assigns `rest_pose = anim.offsets`;
   our previous interpretation as global rest positions was wrong. We write the
   deckhand reference into actual BVH/cache files and read them with unmodified
   `build_inference_batch`. Corrected local offsets agree to **1.16e-6** after BVH
   serialization. All other model-consumed tensors match within `1.2e-7` or
   exactly. The padded parent sentinel was also aligned from -1 to -2; it is not
   consumed by the current learned forward path. This does not claim a full FBX
   cleanup/rig-qualification run.
6. **Deckhand control and one fall rerun.** Recompute features in float32 and fix
   offsets. The known-neutral control improves substantially, justifying one
   full fall rerun. There is no parameter sweep, donor motion, skin adjustment or
   new video generation.

The numerical fault is localized to the image-encoding precision path in this
MPS/PyTorch 2.9.0/transformers 4.57.6 setup. We have not identified the individual
kernel or established that CUDA half precision has the same fault. CPU/MPS parity
of the motion network alone did not validate the upstream image encoder.

## Measured changes

| Check | Original | Corrected | Scope |
| --- | ---: | ---: | --- |
| Official video normalized pose MPJPE | 0.41935 | 0.11089 | 73.6% lower, against supplied 3D positions |
| Official normalized rotation-FK MPJPE | 0.39601 | 0.14752 | 62.7% lower, raw BVH scale accounted for |
| Deckhand neutral position error | 0.28889 | 0.07725 | Rig units, known reference pose |
| Deckhand neutral rotation-FK error | 0.35383 | 0.11885 | Rig units, both fixes applied |
| Fall median bone-length relative error | 69.69% | 24.75% | Geometric diagnostic, not source fidelity |
| Fall mean positions vs rotation-FK distance | 0.23459 | 0.09736 | Rig units; remaining stage disagreement |

Corrected deckhand input features took about 5.71 seconds, including cached model
loads but excluding Python imports, installation and downloads. This is a warm
local run and is not an end-to-end startup benchmark. The motion network remains a seconds-scale
operation. No inference speed conclusion is drawn from comparing cold and warm
runs.

## Visual review and decisions

Agent review, 2026-09-12. `official/comparison_sheet.jpg` samples six phases:
input, supplied 3D motion, failed half-precision positions, full-precision
positions, and full-precision rotation FK. `official/comparison.mp4` preserves
109 frames at 30 FPS. The exact published expected composite was downloaded,
but this is not a pixel-identical reproduction claim.

The corrected deckhand's `comparison_sheet.jpg` samples the same six timestamps
as the original trial. Its `comparison.mp4` preserves 64 frames at 12.8 FPS and
shows the source, raw positions, rotation FK and a 60-degree FK view. Slow preview
uses doubled playback duration, without changing predictions.

Observed: the raw skeleton now stays upright early, tips forward during the fall
and settles horizontally during the prone finish. It no longer collapses around
the hips. Raw positions still have shortened limbs and uncertain hidden-side
depth. Rotation FK spreads the arms/legs away from those positions, including an
extended arm at the initial upright pose and hanging arms during the prone hold.
These are motion failures before skinning. Root translation remains fixed and
does not recover floor placement or world travel.

| Stage | Decision | Evidence / limitation |
| --- | --- | --- |
| Image-encoder precision/reference check | accepted | CPU/MPS float32 and supplied-feature comparisons |
| Custom batch tensor contract | accepted technically | Independent upstream BVH/cache loader audit |
| Official motion control | accepted for integration smoke test | Large improvement and broad action recovery; residual motion error remains |
| Deckhand neutral control | needs_review | Improved but nonzero pose and rotation error |
| Deckhand whole-body motion | rejected for delivery | Broad action recovered; limbs and rotations still wrong |
| Skin / surface contacts | not_checked | No mesh animation or deformation repair after rejected skeleton |
| One-shot finish | needs_review | Horizontal/prone broad action; arms and root placement unresolved |
| BVH roundtrip | accepted technically | Max error `1.97e-6` rig units; exact 12.8 FPS / 64 frames |
| Engine / generalization | not_checked | No engine playback or held-out character/animation validation |

Both BVHs remain diagnostic exports. No user acceptance is inferred. Earlier
rejected artifacts retain their rejection. These findings apply to this
MoCapAnything integration; they do not retrospectively diagnose the earlier
SkinTokens, R-DMesh or tracking experiments.

## Workflow change and next step

The opt-in adapter now uses float32 DINO and local offsets. Preserve these
checks when changing precision, image models, preprocessing or device:

- Compare image features with a fixed supplied reference and CPU control.
- Compare the custom batch field-by-field with the backend's own loader.
- Review raw positions and rotation FK separately on known poses and video.

The saved feature-parity tolerances are regression checks selected after this
diagnosis, not independently calibrated animation acceptance thresholds.

The next substantive task is the **position-to-rotation stage** on the deckhand:
freeze the recovered joint trajectories, then compare the learned rotations
with a kinematic fit that preserves the rig's bone lengths and reference axes.
Measure alignment to the recovered positions and source-visible limbs, retaining
hidden-depth uncertainty. A lower pose-fit error alone cannot establish correct
3D anatomy. No additional fall-video generation is needed to test that hypothesis.

## Reproduction and retained failures

Run in the existing isolated environment after the pinned sample assets are
present. Preserve output directories before repeating inference.

```sh
experiments/out/salvage_mocapanything/venv/bin/python experiments/mocapanything_official_reference.py
experiments/out/salvage_mocapanything/venv/bin/python experiments/mocapanything_dino_parity.py
experiments/out/salvage_mocapanything/venv/bin/python experiments/mocapanything_official_video.py --precision float32
experiments/out/salvage_mocapanything/venv/bin/python experiments/mocapanything_adapter_audit.py
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything.py features --out experiments/out/salvage_mocapanything_corrected
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything.py control --out experiments/out/salvage_mocapanything_corrected
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything.py predict --out experiments/out/salvage_mocapanything_corrected
.venv/bin/python experiments/review_mocapanything_controls.py
.venv/bin/python experiments/review_salvage_mocapanything.py --out experiments/out/salvage_mocapanything_corrected
```

The original `dino_parity.json` diagnostic computed a float16 reference norm
without promoting it and overflowed, reporting a spurious zero cosine. The
corrected diagnostic casts both operands to float32 and is retained as
`dino_parity_corrected.json`; the erroneous diagnostic is preserved as history.
