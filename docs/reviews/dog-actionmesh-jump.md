# Harder dog action: jump on the existing repaired rig

2026-09-16. Completed diagnostic. The user endorsed the repaired trot visually (“that looks
good”) and asked for a harder animal animation. The selected test keeps the same
beagle model and corrected 31-bone SkinTokens binding and changes the action to
one crouch, jump, landing and settle. No new model or SkinTokens prediction, and
no action-specific weight editing is authorized by this experiment's protocol.

One five-second Kling3 pro video was generated from the existing dog reference.
All 31 selected RGB/mask frames were reviewed before GPU submission. The source
contains a clear crouch, takeoff, airborne phase, landing and final settle. The
head top and tail tip briefly clip the image near the apex; this is explicitly
retained as a limitation. Visible body/limb continuity is sufficient for a bounded
recovery diagnostic, not a clean full-visibility reference or contact truth.

The whole five-second interval is sampled at 6 fps (31 frames), unlike the trot's
0–3.75s at 8 fps. Exact source timestamps are recorded. BRIA masks preserve original
pixels and dimensions with no per-frame recentering. ActionMesh uses the same
seed/default spatial/temporal step counts as the trot. Original-mesh dense transfer
and the 220-iteration skeletal fit retain their prior policies; new recovery
registration must be inspected before transferring motion.

This is a held-out action for the fixed skin, not a held-out pose-fitting test:
its own recovered frames are still fitted to the skeleton. Trot endorsement does
not waive its prior whole-fidelity failures or establish landing/loop qualification.
A new action's source and recovery limitations remain separate from binding errors.

Artifacts and protocol: `experiments/out/dog_actionmesh_jump/`.
Frozen binding: `experiments/out/dog_actionmesh/skintokens/paw_binding/rig_data.npz`.

## Completed result

The original dog completes a recognizable jump on the same repaired SkinTokens
rig. Keep this as a diagnostic, not a qualified game animation. Dense transfer
passes its existing geometry/range controls. Skeletal fitting fails the existing
surface, paw-center and fore/aft-range gates; export parity passes separately.
The source and recovered geometry contain flight stretching and tail changes,
so the dense surface is an imperfect motion target rather than 3D truth.

| Measurement | New jump | Existing limit |
| --- | ---: | ---: |
| Dense p95 edge-strain reduction versus unconstrained transfer | 54.0% | at least 30% |
| Dense paw fore/aft range retained | 100.2–105.4% | 85–115% |
| Skeletal p95 surface error / character height | 5.36% | at most 3% |
| Front-right paw p95 center error / height | 3.74% | at most 3% |
| Front-right paw fore/aft range retained | 118.63% | 85–115% |
| Other paw p95 center error / height | 1.44–3.00% | at most 3% |
| Export/reimport maximum vertex discrepancy | 0.0000173 units | below 0.0001 |

These are fidelity-to-transfer checks, not source accuracy or contact tests.
The fore/aft “stride” metric inherited from the trot is only a range diagnostic
for a jump. Both views of all 31 raw, dense and skinned native poses were inspected.
The paws remain recognizable, but turn upward strongly during the crouch. The
skeletal body and landing differ from the dense reference. The fixed skin has
not been edited to rescue this action. The bounded optimizer used 229 evaluations;
this does not establish that the remaining residual is irreducible rig error.

Manual setup was limited to new first-pose surface registration: the same 34
original-dog anatomy points initialized the new source map, followed by calibrated
four-view inspection and refinement, particularly at paws/hocks. Bilateral depth
is approximate. No generated animation frames were hand-posed. Original texture
pixels, geometry and the frozen rig binding are checked separately at delivery.

The comparison has source video, dense original mesh and actual skeletal GLB
playback in columns, with two output views in rows. It uses 24fps interpolation
of the 31 poses recovered at 6fps; interpolation adds no inferred observations.
All 121 skeletal subframes are finite and the 31 native timestamps reproduce the
exported mesh. The one-shot lasts five seconds. GIF repetition is for inspection,
not an accepted loop seam. Source clipping, contacts, body intersections and
in-engine playback remain unqualified. User endorsement applies to the prior
trot, not automatically to this jump.

## Operational failure retained

One Kling video and one ActionMesh inference ran. Cached BRIA masking, dense
transfer and fitting ran locally. No model generation or new SkinTokens GPU job
ran. ActionMesh finished inference and wrote all 31 GLBs, then hit the remote
volume quota writing redundant deformation arrays. The failed run record and
logs remain unchanged. `recover_dog_jump_outputs.py` retrieves those saved GLBs,
checks identical topology and rebuilds arrays using the upstream (-Z, X, Y)
coordinate conversion. No resampling occurred. Transient proxy download errors
were retried; the GPU is stopped. Future dispatches need a quota-aware writable
space check before inference and output retrieval even when a later save fails.

## Artifacts and next evidence

- `experiments/out/dog_actionmesh_jump/comparison.gif` and `comparison.mp4`
- `experiments/out/dog_actionmesh_jump/skeletal/fit/dog-skintokens-jump.glb`
- `experiments/out/dog_actionmesh_jump/skeletal/fit/dog-skintokens-jump.blend`
- `experiments/out/dog_actionmesh_jump/workflow-review.json`: hash-bound delivery audit
- `source-review.json`, `raw-motion-review.json`, `final-visual-review.json`
- `output-recovery.json`: recovered files and explicit zero inference reruns

The phase check exposes an additional substantive failure: the dense/skinned
torso rises only 7.9%/7.8% of rest height at source apex frames12–13. The lowest
paw is 3.5%/4.5% of height below its opening sole reference. This is not a
calibrated ground test, but it contradicts clean flight relative to that inferred
reference. Both representations share the issue; repairing skin alone cannot
restore the missing jump trajectory. The raw torso-patch diagnostic also records
apex rise before transfer, with approximate patch coverage stated explicitly.

Before another GPU run, investigate root travel and source-camera projection,
then separate the dense target's nonrigid shape changes from
articulation-fitting errors on this saved clip. A useful bounded follow-up is a
phase-aware joint fit against reliable body/paw trajectories, with a known-motion
control and fixed skin. Do not add a ground/contact constraint without first
reviewing support phases and the coordinate/floor evidence. This single dog/action
does not promote new universal defaults or demonstrate arbitrary-animal coverage.

The [front-paw diagnosis](dog-jump-front-paw-diagnosis.md) preserves two rejected repairs: a small
weight-only change and a motion fit that improves orientation but pinches the
paws. Paw trajectory checks must not waive deformation or source-orientation errors.
