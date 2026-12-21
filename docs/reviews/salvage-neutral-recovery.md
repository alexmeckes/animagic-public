# Salvage exact starting-pose recovery

**Result: the unchanged starting image produces incorrect inferred joints;
the geometric decoder reproduces neutral exactly when given the correct joints.**
Codex diagnostic review, 2026-09-12. This identifies an upstream recovery failure
on the active character. It does not qualify dynamic decoding, skinning or a walk.

## Controlled test

Following the rejected [walk-first test](salvage-walk-first.md), repeat the exact
original `side_high_tracking.png` as a five-second static clip. FFV1 preserves
all pixels: every one of the 120 decoded frames equals the input PNG exactly.
No generated video, walking motion or prompt variation is involved.

Run one 64-frame local MPS prediction through the same integrated RMBG, float32
feature encoder, MoCapAnything and geometric decoding route as the walk. Reuse
the existing SkinTokens rig, source camera, paired three-quarter neutral
reference, model weights and configuration. No remote pod, new rigging, skin
repair or inference sweep ran. The network prediction took 2.07 seconds;
input and feature workers took 23.67 and 11.94 seconds respectively, excluding
other pipeline overhead/export. These are local timings, not remote startup.

Separately, transform the exact rest joints through the source camera and model
scale and feed them into the same geometric decoder. This control bypasses
joint inference. It retains the learned rotation field solely for API
compatibility; that field is **not** an oracle test of the learned rotation model.
Neutral mesh/rotations/joints provide known truth. This is a calibration pose,
not an unseen pose or dynamic generalization test.

## Results

Errors use common rig coordinates with the root aligned as specified by the
existing root-relative route; no fitted alignment or pose correction is applied.

| Stage | Mean joint error | Worst joint error | Mean mesh error | Worst mesh error |
| --- | ---: | ---: | ---: | ---: |
| Image-inferred joints | 0.07027 | 0.17977 | — | — |
| Learned rotations → FK | 0.12083 | 0.48552 | 0.17478 | 0.52325 |
| Inferred joints → geometric decoder | 0.06109 | 0.17036 | 0.08837 | 0.20229 |
| Exact joints → geometric decoder | 2.97e-17 | 8.16e-17 | 1.18e-8 | 6.75e-8 |

The exact-joint control recovers identity rotations and the neutral evaluated
mesh to numerical precision. Its residual against stored mesh vertices is
float32 binding-weight roundoff; against the same neutral LBS evaluation its
maximum surface error is 2.38e-16. An initial audit assertion below binding
precision failed. The reviewer now retains both comparisons and checks recovery
against the neutral LBS. No prediction, motion, weights or solver settings changed.

Raw inferred mean joint errors include 0.01619 at Waist, 0.04080 at Spine01,
0.05158 at Spine02, 0.03191 at Neck and 0.04155 at Head. Mean absolute camera-axis
errors are 0.02305 horizontal, 0.03820 vertical and 0.04641 depth rig units.
The source-plane and hidden-depth components both fail; this is not solely
invisible-side uncertainty.

The geometric decoder reduces aggregate joint error but leaves Spine02 rotated
32.61 degrees and Neck/Head 37.87 degrees on average away from their known neutral
orientations. These are total 3D orientation differences, not pure pitch angles.
The Head leaf inherits its parent's orientation in the current decoder. Incorrect
short neck/head directions therefore visibly tip the head even when head-position
error seems modest. Root-to-head position tilt alone misses this: its mean
forward-angle error is only 1.19 degrees after decoding. Preserve surface and
orientation checks in addition to skeletal centerlines.

All 64 encoded video feature tensors are identical (maximum difference zero),
yet inferred joints vary over the static sequence: maximum per-joint coordinate
range norm is 0.04574 rig units; decoded range is 0.04972. This range uses
coordinate extrema, not maximum pairwise displacement. Temporal output variation
therefore occurs after the identical feature tensors, not because the source moves.

## Visual review and interpretation

Actual-mesh renders at frames 0 and 32 compare known neutral, learned rotation
output, geometric output and exact-joint control in the source and alternate
camera. The geometric output bows/slumps; the learned output also turns and
misplaces limbs. The exact-joint control matches known neutral. A root-relative
camera-plane skeleton overlay independently shows the initial joint errors.

This supports prioritizing image-to-joint recovery and its conditioning. It does
not isolate foreground extraction, image features, anatomical mapping and learned
pose weights from one another. The static temporal drift is more narrowly located
after feature encoding. The geometric decoder can represent this neutral pose,
but passing neutral with exact joints does not establish robustness to noisy joints,
unobserved leaf orientation, contact recovery or dynamic articulation.

Use this exact-pose check before another walk/tumble run. The next bounded change
should test reference-pose consistency upstream and preserve this case alongside
the articulated controls; do not apply an upright correction to every animation.
Compare per-joint recovery, head orientation and static output drift as separate
results rather than accepting a visually corrected head center.

## Stage decisions and validation

- Intent/source control: established for this exact static reference; no generated
  source motion. Current rig qualification remains unresolved.
- Inferred/decoded motion: rejected against known neutral truth.
- Exact-joint geometric control: passes only this neutral pose and binding check.
- Deformation: wrong-pose mesh differs substantially; no new binding qualification.
- Static hold: fails invariance despite identical source feature tensors.
- Export: diagnostic GLB/BVH and existing reimport checks only. No engine review,
  dynamic/subframe acceptance, solver promotion or user acceptance inferred.

Visual review uses sampled mesh and skeleton sheets; source and output videos
are fully decoded for integrity, not continuously watched. Input/protocol/stage
hashes, zero source-pixel difference, constant features, proper rotations,
Blender/FK parity and export/reimport evidence are saved. The shared summary
withholds approved export. The previous walk's rejection remains controlling.

Artifacts under [`experiments/out/salvage_neutral_recovery`](../../experiments/out/salvage_neutral_recovery):

- [Four-way mesh comparison](../../experiments/out/salvage_neutral_recovery/mesh-comparison-00.jpg),
  [middle-frame comparison](../../experiments/out/salvage_neutral_recovery/mesh-comparison-32.jpg),
  [skeleton comparison](../../experiments/out/salvage_neutral_recovery/skeleton-comparison.jpg).
- `protocol.json`, `stages.json`, `metrics.json`, `validation.json`,
  `artifact-validation.json`, `render-audit.json`, `workflow-review.md`,
  `review-hashes.json` and exact-joint inputs/decoded control.

Reproduce with `.venv/bin/python experiments/salvage_neutral_recovery.py prepare`
then `recover`. Existing stages resume by hash. Audit with
`review_salvage_neutral_recovery.py`; render with background Blender running
`render_salvage_neutral_recovery.py`. Preserve the frozen evidence when testing
any new hypothesis.
