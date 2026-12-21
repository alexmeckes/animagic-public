# Hind-paw deformation correction

This records the correction at `e22ac57`. The newer front-paw review added
sole-surface support and a guard against localized skin distortion; see
[sole-support.md](sole-support.md) for the current optional policy and results.

User review of the first contact-cleaned jump exposed hind-paw crumpling around
takeoff and landing. Passing the floor test had not protected the skinned shape.

## Cause and change

The previous cleanup allowed about 35–40 degrees of additional hind ankle/toe
rotation, including out-of-plane twisting. It also held the recovered body at its
original height even when every foot was below the rest floor. The optimizer could
meet contact targets by folding and compressing the paw mesh.

The current opt-in contact solver now:

- Derives a bend plane from each rest leg chain, falling back to the facing/up
  plane for a straight chain. Cleanup rotates within that plane instead of adding
  arbitrary three-axis corrections.
- Limits terminal paw correction to 15 degrees and upstream leg bending to 60
  degrees. Calf/hock bones can own low skin vertices, so sole ownership alone is
  not used to identify the terminal joint.
- Penalizes additional compression/stretch of edges within the paw's skinned
  ankle/toe region, relative to the incoming solved shape.
- Allows a temporally regularized, upward-only body correction while grounded.
  This avoids folding the paw to compensate for a body that is too low. Horizontal
  root motion and body rotations are preserved outside terminal settling. The
  airborne frames receive neither a body lift nor a leg correction.

The eight-second duration, mesh, weights, material, skeleton, and source tracks are
unchanged. This is a constrained motion correction, not a remesh or new generation.

## Evidence

The RMS change in hind-paw edge lengths introduced by cleanup decreases from
3.704% to 1.459% relative to the incoming motion: a **60.6% reduction**. This is a
skin-deformation proxy, not a ground-truth animation score.

At crouch frame 24, the first-percentile edge-length/rest-length ratio improves
from 0.623 to 0.782 (incoming motion: 0.783). At landing frame 68 it improves from
0.664 to 0.813 (incoming: 0.820). These comparisons isolate the additional crumpling
introduced by cleanup. Original airborne skin deformation remains unchanged.

The maximum added body lift is 3.510% of mesh diagonal. The worst ground overlap
is 0.0088% of diagonal; this is small but not a mathematically perfect floor pass.
The last half-second of paws remains stationary, while the existing strict full
final-second hold still fails.

There is a real tradeoff: moving the body upwards departs from the original image
tracks (median source projection error increases from 2.77 px in the prior contact
candidate to 12.32 px). The ground plane and generated video's projection are not
fully consistent. Do not claim that improved paw shape also proves more accurate
reconstruction. The policy stays optional and the default remains `lock`.

## Reproduce and inspect

Run from `/path/to/animagic`:

```sh
.venv/bin/python experiments/exp_contact_cleanup.py --out experiments/out/paw_deformation_v2
.venv/bin/python experiments/check_paw_deformation.py --out experiments/out/paw_deformation_v2
.venv/bin/python experiments/render_contact_cleanup.py --out experiments/out/paw_deformation_v2 --baseline experiments/out/contact_cleanup/jump/animation.bvh --closeup
.venv/bin/pytest -q
```

The comparison uses the previous contact result on the left and this correction on
the right. Cameras follow horizontal root motion to keep the hind paws large in
frame; use the numeric root measurements to judge drift. The review floor is not
included in the exported character. All 192 GLB poses are reimported and checked
against both the Blender bake and Python skeletal result.
All 42 tests pass. The maximum GLB reimport difference is 0.000098% of mesh
diagonal; Python-to-export difference is 0.000158%.

Artifacts: [close-up comparison](../experiments/out/paw_deformation_v2/jump/closeup/comparison.mp4),
[updated GLB](../experiments/out/paw_deformation_v2/jump/closeup/after_side_high/animated.glb),
[measurement bundle](paw-deformation-results.json).

The bundle also records the same unchanged-policy regressions on walk-to-stop,
fox Walk/Run, biped Walk, and exact-track fox Walk. Ground-truth data scores these
cached reconstructions; it is not used to fit the paw correction. The existing
exact-track diagnostic retains its oracle-observation status.
