# Raccoon ActionMesh → Sol landmarks → original rig

2026-09-16. **First transfer completed on the original textured raccoon and its
existing skeleton. Retain as a diagnostic candidate; paw shape and support remain
unresolved.** This follows the SAM workflow's separation of recovered observations
from target-character anatomy, without claiming SAM-equivalent landmark accuracy.

## What actually ran

- Saved 31-frame ActionMesh reconstruction, 8 fps, timestamps 0–3.75 seconds.
  No new GPU, video, SAM, MoCapAnything or SkinTokens inference.
- `gpt-5.6-sol` inspected four calibrated orthographic views of source frame zero
  and proposed 36 internal anatomical joint centers corresponding to the original
  rig's existing semantic mapping. These are model estimates, not measured joints.
- An overlay review found ear-tip, proximal-tail and snout placement errors. Sol
  corrected those before transfer; both annotation attempts are retained. No
  per-frame landmark redetection or motion-driven annotation tuning was used.
- Each landmark is attached to a fixed neighborhood of source vertices, with
  source-left/right identity frozen. A robust local rigid fit transports the
  internal reference point through the 31 meshes. This uses 128 surface vertices
  for lateral points and 256 for centerline points, Gaussian distance weights,
  and four fixed robust-fit iterations. It suppresses outlier vertex influence;
  it does not classify failed paws, calibrate Sol confidence or enforce contacts.
- The shared geometric joint decoder converts landmark directions into rotations
  on the original 36-bone raccoon rig. Target bone lengths, geometry, weights and
  materials are unchanged. One leg-length scale transfers root displacement;
  one opening-frame vertical registration establishes a diagnostic ground level.
- Native 8 fps skeletal keys, quaternion sign continuity and linear curves are
  exported to Blender/GLB. No temporal smoothing, contact solve, loop closure or
  new skinning was applied. The GIF repeats for inspection only.

Internal centers are inferred directly in source XYZ from calibrated images;
this first implementation does not independently raycast every annotation into
an observed joint. Surface patches then provide persistent 3D correspondences.
Rigid patch tracking can extrapolate a point outside the deforming surface, so
stable vertex identity alone does not establish anatomical validity.

## Evidence and limitations

Artifacts: `experiments/out/raccoon_actionmesh_landmarks/`. `protocol.json` freezes
source arrays, final annotation, original rig/GLB and transfer script hashes.
`surface-patches.json` retains exact vertex memberships and reference weights.
`observations.npz` retains raw landmark trajectories and fit residuals.

The rigid-motion tracking control passes at 7.22e-16 source units; the original
bind-pose control and target bone-length errors are below 4e-16. These isolate
coordinate/math correctness, not semantic or articulated tracking accuracy.

Native-pose Godot 4.7 import/skin verification passes: maximum surface error
3.84e-5 model units (6.19e-5 of target height). The importer was sampled at 16 fps,
with all 31 native 8 fps poses compared. Imported Skeleton3D/AnimationPlayer
transforms and binds were evaluated by CPU skinning; rendered gameplay, contact
and repeated-loop acceptance were not tested.

Codex inspected both sides across all native frames. The broad alternating walk,
head orientation and tail movement transfer recognizably onto the original mesh.
Paws still curl, leg surfaces stretch across joints, and the tail can kink.
Failures are particularly visible around frames 17–19 and 27–30. Foot support is
not solved: the mesh reaches 0.085 units below the opening reference plane,
approximately 13.7% of target height. This is not a calibrated real floor.

The 95th-percentile discrepancy between fitted target joints and scaled source
landmarks is 13.2% of target height, maximum 24.0%. Different proportions contribute
to that residual; it is neither a motion-accuracy score nor evidence of a good fit.
Source patch residuals are largest around several paws and the upper tail.
Sol's confidence scores remain uncalibrated metadata and are not solver weights.

## Decisions

- Source/raw recovery: frozen, with the user's prior “thats not bad!” feedback.
- Annotation: accepted by agent for this bounded diagnostic transfer, with
  explicit hidden-side/internal-center uncertainty and preserved first attempt.
- Transfer execution and export fidelity: passed the stated technical checks.
- Surface/contact quality: not production accepted; retain visible failures.
- Original rig challenge poses, calibrated contact, gameplay, loop, smoothing and
  cross-character generalization: not checked.
- Current candidate user acceptance: none; do not inherit acceptance from the raw
  ActionMesh surface or the earlier human SAM route.

The next bounded improvement should investigate foot orientation and anatomical
joint fitting on the frozen observations, with source fidelity and stride bounds.
Separate inherited skin problems from pose problems before editing weights. Do
not respond with an unchanged GPU rerun or more whole-body smoothing.

Reproduction scripts: `prepare_actionmesh_landmarks.py` creates calibrated source
views; the saved Sol annotation is a reviewed input, not a deterministic model
rerun. `transfer_actionmesh_landmarks.py`, `render_actionmesh_landmark_transfer.py`,
`package_actionmesh_landmark_transfer.py` and
`verify_actionmesh_landmark_transfer.py` produce the inspected candidate. Large
artifacts remain local. `workflow-review.json` binds final decisions to hashes.
