# Coupled front-paw landing repair

The landing over-bend is corrected on the original textured beagle by fitting the
paw and its connected lower leg through the elbow together. The final delivery is
`experiments/out/dog_actionmesh_hurdle_landing_repair/`. Only frames20–22
(3.33–3.67seconds) change; all28 other poses are exact copies of the prior transfer.
The paw center path, torso, hind limbs and tail remain unchanged.

This is a local repair on the novel-motion video-reconstruction path. It uses
saved CPU surface motion and exports morph targets. No new GPU inference, source
generation, SkinTokens, TypeSafe call or bone-rig fit ran.

## What changed

The rejected short-collar fit concentrated the orientation correction below the
wrist. The coupled solve extends the free region from rest Z0.14 to0.245, through
the elbow, with a hard outer boundary and rigid distal paw. Four-hop topology
neighborhoods encourage coherent local shape. The original transfer's
inverse-length springs and virtual seam links are retained to keep adjacent
surface panels together. A hard8%-height displacement budget applies to the paw
target and each free collar vertex. Paw centers remain exact.

The first coupled attempt omitted those seam springs. It visibly crinkled the
upper foreleg and failed strain/displacement checks; its output and rejection are
preserved in `dog_actionmesh_hurdle_coupled_front_leg/`. The structural correction
is preserved in `dog_actionmesh_hurdle_coupled_front_leg_seams/`. No threshold was
relaxed. The final delivery scopes this solved result to the previously reviewed
landing interval (source review: approximately2.8seconds), removing unnecessary
changes to the earlier crouch. Phase selection is reviewed case data, not a
claimed automatic phase detector; the angle policy alone triggers20–22 in that
interval.

## Checks and result

| Check | Result |
| --- | --- |
| Front-left relative flexion at frames20/21/22 | 81/105/73 →26/27/31degrees |
| Paw center error | <4e-16 |
| Protected body and earlier action | Exact |
| Largest vertex change / character height | 8%, constrained |
| GLB reimport,31 poses plus30 midpoints | Maximum error2.47e-7 |
| Original embedded texture | Exact bytes |
| Original geometry count, UVs, face indices | Preserved |

Angles are the X component of the rotation vector between fitted paw/forearm
surface frames, not measured canine joints. The changed lower leg participates
in the after measurement; comparison against the frozen forearm gives45/50/45
degrees. The worst frame's rotation target stops short of45degrees to obey the
motion budget. This is a stylized prior, not a universal anatomical limit.

The former short collar's strain p95 increases0.266→0.315 while remaining within
the predeclared allowance; the wider coupled region stays approximately constant
(0.292→0.290). Do not describe every local strain measure as improved. The rigid
control is exact and a nontrivial world-transform equivariance control differs by
less than2e-14. Some fits reach the60-iteration cap; strict convergence is not
claimed for every pose.

Codex inspected every pose from both sides and a three-quarter view, including
enlarged20–22 landing comparisons. The over-curl and sharp short-collar wrist
crease are relieved; the foot keeps its volume and the lower-leg connection is
smoother. Ordinary low-poly faceting remains. The final scoped output reuses the
exact reviewed solved landing poses and exact original poses elsewhere.

Retain this as the repaired candidate for user review, not global solver-default
promotion or full-action acceptance. Existing tail-pose, contact, trajectory,
crouch and temporal-window limitations remain. Contact, intersections, target
engine playback and generalization are unqualified. The end GIF repeats a one-shot;
it is not a seamless loop. MP4 frames repeat the6-fps recovered poses; the GLB
interpolates linearly.

## Artifacts and reproduction

- `dense/dog-dense-transfer.glb` and `.blend`: final animated original mesh.
- `comparison-quarter.mp4`: complete baseline/repair comparison.
- `ending-quarter.gif`: landing/end comparison with front-leg closeups.
- `workflow-review.json`, `metrics.json`, `dense/roundtrip.json`: hash-bound evidence.
- `repair_hurdle_coupled_front_leg_seams.py`: coupled fit, controls and metrics.
- `package_hurdle_landing_repair.py`: reviewed phase scoping, validation and snapshots.

Preserve the rejection of paw-only rotation. Treat paw orientation, joint
attachment and nearby limb deformation as a coupled problem, preserve mesh seam
constraints when changing solvers, and explicitly scope a repair to the intended
phase before it changes other good motion.
