# Deckhand: inference-time pose/rotation memory

The 17-entry calibration library **does not improve the video-driven result**.
Rotation-FK error with exact held-out joint input improves 2.6%, but with saved
video-inferred joints it worsens 0.2%. The unseen-orientation subset worsens 4.6%
with inferred joints. The saved fall still has incorrect spread/hanging limbs.
Retain the trial as diagnostic evidence; do not promote this library to a default.

## Frozen experiment

Novel-motion video reconstruction, continuing the
[upstream reference-conditioning test](salvage-mocapanything-upstream-controls.md).
The baseline is that test's three-quarter-reference candidate with one neutral
pose/rotation memory entry. Preserve the same conditioned SkinTokens deckhand,
reference, image features, joint names, topology, scale, local rest offsets and
checkpoint. The active action remains the same root-relative five-second AI fall,
64 frames at 12.8 FPS, with a one-shot prone finish.

The model already supports pose/rotation examples through `memory_pose` and
`memory_rot6d`. This test changes those inference inputs only; no weights are
trained and no predicted motion is repaired afterward. Actual services are local
MPS float32 MoCapAnything and Blender calibration renders. Saved DINO embeddings
are reused. No remote GPU, new SkinTokens, new video, donor animation or fit runs.

Artifacts: `experiments/out/salvage_mocapanything_memory/`. `protocol.json` freezes
the angle table, evaluation split, input/model/script hashes and one-bank budget
before execution. Baseline and previous rejected outputs remain unchanged.

## Calibration and exclusion controls

Keep the existing neutral reference and add four deterministic asymmetric limb
configurations at four body orientations: yaw -60, 0 and 60 degrees while upright,
plus a 60-degree forward pitch at zero yaw. Shoulder, elbow, thigh and knee angles
are fixed in the protocol. No evaluation skeleton or recovered trajectory is
copied into the bank. The memory is expressed in the reference camera frame with
canonical local rotations, normalized using the unchanged rig scale.

Independent canonical FK agrees with memory positions within `2.22e-16` normalized
units. BVH write/read FK agrees within `2.02e-6` rig units. Blender applies all 17
poses to the actual saved GLB and verifies its resulting heads within `1e-5`.
The calibration mesh sheet is inspected; these images do not enter the model and
do not establish skin readiness. Pose/twist choices are character-specific priors.

Evaluation reuses six known rendered poses from two cameras. Exclude both neutral
cases from the primary mean; one is exactly the existing reference. All ten
non-neutral case poses are absent from memory, with nearest-example mean joint
distance at least 0.02485 rig units. The four forward/prone cases additionally
exclude calibration body orientations: nearest root rotation differs by 20–53.6
degrees. Other limb-articulation tests can share a calibration body orientation.
Two views of the same pose are related controls, not independent dynamic actions.

## GPU execution and results

First run twelve exact-joint baseline/bank pairs through the rotation stage.
Then evaluate the bank on twelve frozen video-joint predictions and replay one
baseline for parity. Finally run the complete video-to-position-to-rotation model
once on the saved fall with the new memory.

An input hook on the actual memory encoder confirms one entry for baseline calls
and all 17 for candidate calls; no hidden subsampling or neutral-only fallback
occurs. Baseline replay differs by at most `1.27e-7` rig units. The fall's image-to-
joint output changes only by numerical noise (`2.22e-8` maximum): the tested change
is isolated to learned rotation recovery. The batch audit confirms only the two
memory fields changed and validates padding.

Errors below are mean Euclidean joint distances after rotation FK, in rig units,
against the known rendered skeleton. These are not angular errors.

| Input / evaluation subset | Neutral memory | 17-entry memory | Change |
| --- | ---: | ---: | ---: |
| Exact joints / ten held-out articulations | 0.07772 | 0.07571 | 2.6% better |
| Exact joints / four unseen orientations | 0.08413 | 0.08313 | 1.2% better |
| Inferred joints / ten held-out articulations | 0.12198 | 0.12222 | 0.2% worse |
| Inferred joints / four unseen orientations | 0.14622 | 0.15299 | 4.6% worse |

Exact-joint case means regress for side-view left-step and prone-reach controls.
With inferred joints, those cases and three-quarter forward/prone reaches regress.
Exact-joint left-leg regional error rises from 0.05788 to 0.07053; with inferred
joints, left-arm and left-leg regional means also worsen. The exact-joint unseen-
orientation 95th percentile worsens despite its small mean improvement. Full case,
region and percentile results are in `comparison_metrics.json`.

The saved fall has no 3D ground truth. Internal agreement between raw joints and
rotation FK improves from 0.09148 to 0.08785, but left-leg disagreement rises from
0.07009 to 0.09694. Mean FK change is 0.03360 rig units; bone lengths remain exact
within `3.58e-8`. FK acceleration decreases slightly, 0.96581 → 0.95040 rig units/s².
Neither internal agreement nor reduced acceleration proves correct motion.
Source and orthogonal phase/transition sheets retain the unconvincing initial arm
spread and hanging limbs through landing. The animation remains rejected.

After model loading, the exact-joint comparison takes 3.78 seconds; predicted-joint
controls, baseline replay and the complete fall pass together take 5.00 seconds.
These are local execution measurements, not remote-GPU startup or end-to-end
pipeline benchmarks. No paid pod remains running.

## Review and consequence

Codex agent, 2026-09-12. Calibration renders, exact/inferred control sheets from
both cameras, and fall phase/transition sheets with an orthogonal view were
inspected. Normal and half-speed previews were generated and decoded; continuous
or engine playback is not claimed. `workflow_review.json` binds decisions to
the current artifacts. There is no user acceptance.

| Stage | Decision |
| --- | --- |
| Memory coordinate/split/input checks | accepted technically |
| Actual memory consumption / baseline parity | accepted technically |
| Library as a video-inference improvement | rejected for promotion |
| Whole-body fall animation | rejected for delivery |
| Root travel / contacts / skin / engine | not_checked |
| One-shot finish | needs_review; recognizable prone phase only |

The useful workflow addition is the paired test: evaluate a conditioning change
with exact joints and with frozen video-inferred joints, while checking actual
memory consumption and evaluation exclusions. A small exact-input gain can
disappear or reverse under the errors of the preceding learned stage.

This one library is insufficient; it does not establish that every memory design
must fail. A larger bank or another full run needs a new hypothesis. Keep the
rotation-stage exact-joint failures as the diagnostic target before investing in
further skin repair or claiming a stronger complete video-to-animation workflow.

## Reproduction

Prepare and inference stages refuse to overwrite completed outputs. Preserve the
trial and explicitly choose a separate directory for a changed experiment.

```sh
.venv/bin/python experiments/salvage_mocapanything_memory.py prepare
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_memory.py
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything_memory.py oracle
.venv/bin/python experiments/review_salvage_memory.py oracle
# Inspect exact-joint controls before the bounded predicted-joint/fall comparison.
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything_memory.py predict
.venv/bin/python experiments/review_salvage_memory.py predicted
.venv/bin/python experiments/audit_salvage_memory.py
```
