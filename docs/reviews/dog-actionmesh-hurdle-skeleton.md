# Repaired dog hurdle motion fitted to the existing skeleton

2026-09-17. The original textured dog now has a real bone-driven version of the
repaired hurdle animation. The preview shows the actual animated joint hierarchy
over the skinned mesh. **Conversion/export completed; visual fidelity is still
below the preserved dense reference.** This is a diagnostic skeletal asset,
not an accepted production animation.

## Inputs and controlled fitting

Path: novel-motion video reconstruction. This local stage reuses the saved
ActionMesh recovery, repaired original-mesh motion, and existing 31-joint
SkinTokens skeleton with the earlier wrong-leg paw-binding correction. No GPU,
SkinTokens prediction, TypeSafe call or video generation ran. No manual animation
poses, skin edits, bone scaling or morph residual were added.

The immutable target is
`experiments/out/dog_actionmesh_hurdle_landing_repair/dense/candidate.npz`.
The rig is identical to `dog_actionmesh/skintokens/paw_binding/rig_data.npz`.
The later stiff-paw binding variants retain their prior rejection and were not
used. The original rig's whole-animation qualification failures remain recorded.

One full-body fit adjusts joint rotations and root translation, preserving
hierarchy, rest offsets, lengths and corrected weights. It uses the existing
3,000 surface samples, 220-iteration CPU LBFGS policy and exact rest opening.
All 31 poses at 6fps are fitted. This is a centered five-second one-shot; removed
source travel is not recovered, and no obstacle or ground-contact constraint is
introduced.

| Check | Selected first fit | Longer diagnostic | Existing threshold |
| --- | ---: | ---: | ---: |
| Surface RMS / height | 2.38% | 2.02% | Reported |
| Surface p95 / height | 4.97% | 4.21% | At most 3% |
| Left-front paw center p95 / height | 2.64% | 2.55% | At most 3% |
| Right-front paw center p95 / height | 2.72% | 2.47% | At most 3% |
| Left-front paw/wrist edge log-strain p95 | .118 | .225 | Diagnostic comparison |
| Right-front paw/wrist edge log-strain p95 | .112 | .230 | Diagnostic comparison |

The first fit passes paw-center, forward/back range and opening checks but fails
surface fidelity. Because its objective was still falling at the fixed budget,
one 1,000-iteration continuation tested convergence with all other settings fixed.
It improves surface distance but roughly doubles front-paw/wrist strain. It is
**rejected as an improvement**, and the less distorted first fit is delivered.
The folder named `converged` holds this budget-limited diagnostic; its name does
not establish mathematical convergence. No further fitting or threshold tuning
was performed. Longer optimization is not a deformation repair.

Agent visual review covered all native poses in both three-quarter views using
same-camera dense/skinned comparisons. The recognizable action and original
character survive, but torso shape changes and imperfect front-leg/paw poses
remain, especially during crouch, flight transition and landing. The review is
ordered-frame inspection, not user acceptance or independent engine playback.
The exact delivered GLB was rendered at 24fps on the near side and at all native
poses on the opposite side. The output's extra timestamps interpolate the six-fps
recovery; they are not new observations.

## Serialization and engine checks

Sparse six-fps export exposed an interpolation mismatch: native bone poses match,
but the longer-fit Godot subframes differed by up to .01210 normalized model
units from Blender's component-wise quaternion interpolation. A fixed 96fps bake
reduced the error substantially, but the selected first fit still exceeded the
unchanged 1e-4 parity threshold (.0001805 maximum). Doubling export sampling to
192fps brought the independent 60fps engine check below that threshold. These
are packaging changes to identical fitted motion, not new solves or smoothing.
The failed sparse and 96fps candidates are retained. This high bake rate is a
case-specific diagnostic delivery choice, not a promoted general workflow default.

Final checks on `delivery/dog-skintokens-hurdle.glb`:

- One skin, 31 joints, one five-second action and **zero morph targets**.
- Actual Blender skin agrees with the numerical fit within 2.75e-7 units.
- Blender reimport at 121 timestamps, including time zero: maximum error 2.22e-5.
- Godot 4.7 import, actual animated skeleton transforms and CPU skin evaluation
  at 301 timestamps/60fps: maximum error **4.89e-5**, under the 1e-4 threshold.
- Bone-length variation below 1.5e-7 units; original texture pixels exact.

Godot verification is headless transform/skin evaluation, not rendered engine
playback or validation of contacts, collisions, root travel, joint limits or
gameplay blending. Export parity does not waive the failed surface-fidelity gate.

## Deliverables and reproducibility

Everything is under `experiments/out/dog_actionmesh_hurdle_landing_rig/`:

- `ai-video-and-rigged-dog.mp4` / `.gif`: synchronized AI video left, actual
  bone-driven dog right, with cyan parent/child joint centers projected from the
  same armature. This is an x-ray overlay; it is not a separate invented rig.
- `dense-vs-skeleton.mp4` / `.gif`: unobscured native-pose comparison to expose
  conversion losses.
- `delivery/dog-skintokens-hurdle.glb` and `.blend`: selected skeletal asset.
- `fit/`, `converged/`, `selected96/`, `delivery96/`: preserved numerical and
  packaging trials, including the longer-fit deformation regression.
- `workflow-review.json`, `deformation-comparison.json`, delivery roundtrip and
  texture reports, `godot_check/`, and `executed-scripts/`: evidence and hashes.

Scripts: `fit_hurdle_existing_skeleton.py`, its `_converged.py` continuation,
`export_hurdle_existing_skeleton.py`, `validate_hurdle_skeleton.py`,
`audit_hurdle_skeleton_delivery.py`, `render_hurdle_skeleton_review.py`, and
`package_hurdle_skeleton.py`. Export with `-- delivery --bake-fps 192`; render
with `-- --fit delivery`; validate with `-- delivery`. Godot uses the saved
`sample.gd` with sample FPS 60 and import-bake FPS 192. Fits refuse to overwrite
completed motion. Consult the saved selection and protocols before reproducing.

The workflow must label dense morph animation and skeletal animation separately.
Fitting/exporting the existing skeleton is a required explicit stage for a
bone-driven deliverable. Preserve the good dense target and inspect local paw
shape as well as global fit distance; do not optimize away that distinction.
Further improvement should isolate the torso and limb binding/kinematic limits
against this frozen target, rather than rerun video recovery or extend the same
unconstrained fit again.
