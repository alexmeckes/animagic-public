# Deckhand: upstream articulated controls and reference conditioning

A three-quarter reference reduces **raw joint error by 11.0%** and raw
rotation-FK error by **9.8%** across the frozen known-pose controls. This changes
the learned inference inputs; no kinematic cleanup follows the model. The saved
AI fall changes only modestly and remains rejected for delivery.

The controls also expose a separate problem: supplying exact joints to the
rotation stage still produces substantial arm errors. Better image conditioning
alone cannot be assumed to fix the complete video-to-animation path.

## Frozen scope

Novel-motion video reconstruction, using the same conditioned SkinTokens Salvage
deckhand, same five-second AI fall, corrected local skeleton offsets, full-precision
image encoder, checkpoint and semantics. This follows the unsuccessful
[downstream hinge trial](salvage-mocapanything-hinges.md) by examining raw inference.

Actual services: Blender 5.1.1 renders known controls; local Apple MPS runs
float32 DINOv2 and both MoCapAnything stages. No remote pod, R-DMesh, fal, generated
additional view, new SkinTokens prediction, donor motion or fitted cleanup runs.
The target fall stays 64 frames at 12.8 FPS, root-relative, one-shot into a prone
phase. Floor, root travel, contacts and skin remain unqualified.

Artifacts live in `experiments/out/salvage_mocapanything_upstream_controls/`.
`protocol.json` freezes input/model/script hashes, the six poses, two cameras,
metrics and one reference-variant budget before inference. `candidate_decision.json`
records the baseline evidence before executing the changed reference. All prior
predictions are preserved.

## Known-image controls

Six deterministic poses: neutral, lowered arms, elbow bends, left step, forward
reach and prone reach. Each is rendered from the original side camera and one
camera turned 45 degrees toward the front. These are articulation probes, not
hand-authored ground truth for the AI fall or a physically validated fall animation.
The two views of each pose are related controls, not 12 independent actions.

Blender applies the known matrices to the actual saved GLB. Its resulting joint
heads agree with the CPU targets within `7.0e-8` rig units. All 12 silhouettes fit
inside the images. Exact alpha, padded crops and actual encoder tensors are saved.
The newly rendered side-neutral image reproduces the earlier reference embedding
at cosine 1.0 to displayed precision, supporting continuity with the existing test.

Visual inspection reveals a useful ambiguity: the neutral skeleton's arms are
outstretched, but they project down the body in the side image. The three-quarter
render exposes the spread and separates the sides. No inference of a wrong
rest-pose/mesh pairing is made; the exact Blender audit agrees.

Each control repeats its image features for 16 frames. Baseline tests run both:

1. Image → predicted joints → predicted rotations/FK.
2. Exact known joints → predicted rotations/FK, using the existing reference-only
   memory. This diagnostic bypasses the first stage for rotation input; it never
   supplies ground truth to the saved fall.

Baseline raw position error is 0.08052 rig units, raw rotation-FK error 0.13283,
and exact-joint rotation-FK error 0.08415. The latter remains 0.13269 for the left
arm and 0.16147 for the right arm. Rotations visibly fail even with correct joints.
Image inference also shortens limbs and struggles on the prone controls, where
temporal evidence is deliberately absent. Static failures do not by themselves
establish performance on a dynamic clip.

## One input change

Replace the side-neutral reference with the three-quarter-neutral render and its
matching camera-space skeleton/root rotation. Update the reference-only rotation
memory consistently. The same target image features, skeleton topology, rest
offsets, joint-name embeddings, normalization scale, checkpoint and precision are
used. This is a reference-conditioning bundle, not an image-only ablation.

The saved fall batch audit confirms that only these fields change:
`ref_image_embed`, `ref_position`, `ref_rot6d_a`, `memory_pose`, `memory_rot6d`,
and the corresponding reference-placeholder `position`/`rot6d_a` sequences.
The fall runs with `pose_source_mode='pred'`; placeholders are not supplied as
known motion. There is no model training, learned-weight change or manual pose
correction in the fall output.

## Results

MPJPE is mean Euclidean joint error in rig units against the known rendered
skeleton. All 12 case-level raw position means improve. One rotation-FK case
regresses: side-view lowered arms, 0.10739 → 0.11062. Regional averages all improve,
but per-pose regional residuals remain saved so aggregate gains cannot hide them.

| Known-pose measure | Baseline | New reference |
| --- | ---: | ---: |
| Raw position mean | 0.08052 | 0.07166 |
| Raw rotation-FK mean | 0.13283 | 0.11981 |
| Side prone position | 0.14926 | 0.10098 |
| Three-quarter prone position | 0.15773 | 0.12600 |
| Left-arm position, all controls | 0.11134 | 0.09130 |
| Right-arm position, all controls | 0.10323 | 0.09121 |

The original neutral is also the baseline reference; the new three-quarter neutral
is also the candidate reference. Treat those two identity cases separately from
the other articulation probes. No shared-default or dynamic generalization claim
follows from this set. The largest gain is on the prone static probes.
Excluding both neutral identity cases, raw position error improves 12.1%
(0.08232 → 0.07235) and rotation-FK error improves 11.2% (0.13730 → 0.12198).

The saved AI fall has no known 3D target. Mean raw joint change is only 0.00821
rig units. Position/rotation-FK disagreement decreases from 0.09736 to 0.09148,
which is internal agreement, not source accuracy. Median inferred shin lengths
remain short: left 54.3% → 57.6% of actual, right 50.2% → 50.5%. Joint acceleration
slightly increases, 1.598 → 1.611 rig units/s². The right clavicle-to-shoulder segment
length ratio worsens, 28.6% → 26.3%; do not present the length changes as universal
improvement.

Source and orthogonal skeleton sheets show essentially the same broad fall, with
incorrect spread/hanging limbs in learned-rotation output. The input improvement
is measurable on controls but insufficient for the intended animation.

Execution reused loaded models within each stage. DINO processing of the 12
controls took 0.94 seconds after loading; the 24 baseline calls took 5.43 seconds,
and the 12 candidate control calls 2.82 seconds. These exclude model startup,
rendering, review and the separate saved-fall call, so they are not end-to-end
pipeline timings. No paid GPU was left running.

## Review and workflow consequence

Codex agent, 2026-09-12. Known-pose mesh/control sheets and source/orthogonal fall
phase sheets inspected. Normal and half-speed raw-output videos generated and
decoded; continuous or target-engine playback is not claimed. `validation.json`
checks frozen inputs, changed fields, exact control targets, image framing and
preview timing. `workflow_review.json` binds decisions to current artifact hashes.

| Stage | Decision |
| --- | --- |
| Render/input correspondence and saved-input checks | accepted technically |
| Reference conditioning experiment | retain as measured candidate improvement |
| Raw learned rotation quality | rejected on known controls and fall |
| Whole-body delivered animation | rejected |
| Contacts / skin / root travel / engine | not_checked |
| Shared-default promotion | not established |

The reusable prework is now concrete: render known articulation images with exact
joint targets, verify the actual encoder input, evaluate raw video-to-joint output,
then test the rotation stage with exact joints to separate its failures. Keep
reference view/image/3D pose together and inspect side ambiguity before inference.

The next upstream hypothesis is character-specific **rotation calibration memory**.
The current adapter supplies only one neutral pose/rotation pair to a model that
accepts a pose/rotation memory bank. Test independent articulation examples in that
input, with held-out poses and camera/root orientations excluded from calibration.
Check exact-joint rotation recovery first, then raw-video recovery; otherwise a
memory improvement could simply memorize its evaluation poses. This follow-up is
not executed or claimed successful here.

## Reproduction

Prepare/baseline/candidate stages refuse to overwrite existing trial outputs.
Preserve this experiment and explicitly choose a separate directory for a new run.

```sh
.venv/bin/python experiments/salvage_mocapanything_upstream_controls.py prepare
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_upstream_controls.py
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything_upstream_controls.py features
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything_upstream_controls.py baseline
.venv/bin/python experiments/review_salvage_upstream_controls.py baseline
# Inspect controls before executing the frozen reference change.
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything_upstream_controls.py candidate
.venv/bin/python experiments/review_salvage_upstream_controls.py candidate
.venv/bin/python experiments/audit_salvage_upstream_controls.py
```
