# Deckhand: geometric joint-to-rotation decoding

The anatomical decoder reproduces six exact authored poses, including rotations
and the actual Blender mesh. On video-inferred joints, however, it provides no
meaningful joint improvement over our minimum-swing prototype and increases mean
surface error by 2.5%. Retain the implementation as an opt-in diagnostic; do not
promote anatomical roll or deliver the fall as approved animation.

## Intent and frozen experiment

Novel-motion video reconstruction on the same Salvage deckhand and five-second
AI fall, continuing the [rotation-stage investigation](salvage-mocapanything-memory.md).
The rig and weights remain the conditioned SkinTokens binding in
`runs/salvage-conditioned-tumble/rig/`. Reuse the three-quarter-reference
MoCapAnything joint predictions from `salvage_mocapanything_upstream_controls`.
Only local NumPy/SciPy decoding and Blender rendering ran in this trial: no new
learned inference, remote GPU, rigging, skin repair or donor animation.

The change replaces learned rotation recovery **after video-to-joint inference
and before applying motion to the mesh**. It does not improve the GPU's predicted
joints. Input world coordinates are Z-up in rig units. The fall remains
root-relative: 64 frames at 12.8 FPS, with a one-shot prone finish intended.

`experiments/out/salvage_geometric_decoder/protocol.json` freezes inputs, solver
hashes, anatomical assumptions and budget before execution. One configuration:
six exact controls, one deliberately unobservable wrist control, twelve saved
inferred-joint controls and one saved fall. Baselines are unchanged learned
rotations and the earlier direction-based geometric initializer. There is no
endpoint optimization or parameter sweep.

## Decoder and observability

`animagic/pose_decode.py` preserves rest lengths and uses branch directions to
recover orientation. Elbow/knee planes resolve upper-arm/thigh axial roll using
explicit hinge axes and bend limits. Weak planes below sin(5 degrees) retain
transported prior roll and emit uncertainty. Missing directions and incompatible
bend angles are flagged. Leaf local orientations retain the reference prior.
The four hinge definitions are specific to this character, not universal defaults.

| Evidence | Inferred assumption | Remaining uncertainty |
| --- | --- | --- |
| Exact rig heads, hierarchy and authored controls | Four hinge axes and bend ranges | Arbitrary non-hinge articulation |
| Frozen near/far limb predictions | All video joint directions and depth | True occluded limb motion and side identity |
| Torso branches and head position | Reference head/hand/toe local orientation | Leaf twist cannot be observed from joint heads |
| Source images and saved camera transform | Fixed root and weak-plane roll continuity | Floor, root travel, contacts and hidden depth |

## Known-pose and noisy-input results

The six exact poses are neutral, arms lowered, elbow bends, left step, forward
reach and prone reach. They satisfy the declared hinges and reference leaf
orientations; they are not a test of arbitrary unrestricted human motion.
Each is decoded independently. Maximum joint error is below `4e-16` rig units,
rotation error below `7e-14` degrees, and computed surface error below `6e-16`.
Actual evaluated Blender meshes match exactly in all six poses from both cameras.
The previous geometric prototype has up to 9.53 degrees rotation error and
0.01337 maximum surface error on these same exact inputs despite matching joints.

A seventh control rotates the left hand 45 degrees without moving any joint
heads. The decoder necessarily misses that twist: maximum surface error is
0.05172 rig units. Correct joint locations alone cannot establish correct skin
deformation. Equality against authored poses also does not qualify this binding
as deformation-ready.

For frozen video-inferred joints, primary means exclude both neutral cases and
cover ten nonneutral cases: five poses from two related cameras, not ten
independent dynamic actions. Errors are against the known rendered truth.
Surface errors use corresponding vertices and identical frozen weights.

| Mean error, rig units | Learned rotations | Old geometric | New anatomical |
| --- | ---: | ---: | ---: |
| Joint positions | 0.12198 | 0.07200 | 0.07200 |
| Mesh vertices | 0.17183 | 0.08995 | 0.09219 |

The new decoder reduces joint error 41% versus learned rotations, but the old
prototype already supplies essentially that entire gain. Added anatomical roll
increases surface error 2.48% versus the prototype and worsens seven of ten
nonneutral case means. The three-quarter forward-reach case is a prominent
regression: mean mesh error rises from 0.04894 to 0.06152, including right-leg
regional error from 0.04394 to 0.12340. Full case and regional results remain in
`comparison_metrics.json`; skin-weight region assignments are inferred labels.

## Same fall and actual mesh

No 3D truth exists for the AI fall. Agreement to inferred joints changes from
0.09148 with learned rotations to 0.05745 with the prototype and 0.05742 with
the new decoder. This is internal agreement, not measured reconstruction accuracy.
New versus old geometric joint displacement averages only 0.000114 rig units,
while global orientations change by 23.58 degrees on average. Joint acceleration
is 2.117 rig units/s² versus 2.121 for the prototype and 0.966 for learned output;
this is not a smoothness improvement over learned rotations.

Bone lengths and rotation orthogonality pass numerical checks. Weak bend planes
occur at frames 10, 12 and 25; hinge-angle conflicts occur at frames
0, 6, 7, 9, 10, 11, 12, 13, 14, 25 and 27. No directions are missing. BVH
roundtrip joint error is `1.82e-6` or less. Decode time is approximately 0.04
seconds, excluding imports, controls and rendering; this is not an end-to-end
or GPU-startup benchmark.

Skeleton review preceded a diagnostic mesh comparison with unchanged binding.
Sampled mesh phases read upright-to-fall-to-prone better than learned rotations,
but far-arm spread, landing limb directions and hand/head orientation remain
unconvincing. No contact or root-motion recovery was added. The alternate mesh
camera orbits 90 degrees around world Z; the skeleton's additional camera uses
a camera-space orbit, so these are not identical alternate camera transforms.
Review crops use one fixed union over all variants/frames, not per-frame centering.

Artifacts under `experiments/out/salvage_geometric_decoder/` include:

- `mesh_preview.mp4`: source, new decoder on mesh, new decoder from another angle.
- `mesh_comparison.mp4` and `_slow.mp4`: source, learned, old geometric, new geometric and other view.
- `skeleton_comparison*.mp4`, phase/transition sheets, and `known_mesh_sheet.jpg`.
- Saved transforms, uncertainty flags, metrics, Blender audits and diagnostic BVH.

## Review and workflow consequence

Codex agent, 2026-09-12. Inspected the full known mesh sheet, skeleton phases,
mesh phase/transition sheets and compact preview frame 28. Normal/slow previews
were generated and decoded. Continuous playback and target-engine review were
not performed. `workflow_review.json` binds this decision to artifact hashes.
There is no user acceptance; all previous rejections remain preserved.

| Stage | Decision |
| --- | --- |
| Exact eligible pose/rotation/mesh controls | accepted technically |
| Length, rotation, uncertainty and BVH checks | accepted technically |
| Anatomical roll as default video improvement | rejected for promotion |
| Whole-body fall motion | rejected for delivery |
| Surface correspondence on known poses | checked; not binding approval |
| Root travel | not recovered |
| Contacts / deformation readiness / engine | not_checked |
| One-shot finish | needs_review |

Five unit tests passed, covering orientation recovery, contradictory lengths and
bounds, weak planes, missing directions and invalid input. Compilation and
`git diff --check` passed. The API remains opt-in and is not wired into the
automatic production route.

Keep paired exact-input and inferred-input controls **plus surface error** as a
rotation-stage gate. Joint scores can remain unchanged while roll damages the
mesh. The next useful hypothesis is confidence-aware bend-plane estimation under
video joint noise, with these frozen surface regressions as rejection cases.
Hand/head orientation, root travel and landing contact need additional evidence;
adding hinge constraints cannot infer them from absent observations.

## Reproduction

Completed decode stages refuse overwrite; use a separate output for any changed
hypothesis. Inspect controls before the fall, then skeleton before mesh review.

```sh
.venv/bin/python -m pytest tests/test_pose_decode.py -q
.venv/bin/python experiments/salvage_geometric_decoder.py controls
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_geometric.py -- controls
.venv/bin/python experiments/review_salvage_geometric.py known
.venv/bin/python experiments/salvage_geometric_decoder.py fall
.venv/bin/python experiments/review_salvage_geometric.py skeleton
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_geometric.py -- fall
.venv/bin/python experiments/review_salvage_geometric.py mesh
.venv/bin/python experiments/audit_salvage_geometric.py
```
