# Turning hop: skeleton inside motion recovery

**Result: retain as an improved skeletal feasibility diagnostic, with landing
motion and local deformation still rejected. This is an agent-annotated test,
not a validated automatic landmark pipeline.**

The original textured beagle now performs a recognizable turn, paw lift and
crouch without the temporal decoder's sheet-like mesh stretching. The selected
candidate is a real 31-bone skinned export with no morph targets. It still differs
from the source: the landing is too compressed, head pitch and hind-leg poses
are imperfect, and one front paw remains tilted. The underside and hind-leg
transition distort. These failures prevent motion/deformation acceptance.

## Controlled change

Same original AI turning hop, frames 15–19 (2.50–3.17 seconds), original mesh,
existing SkinTokens skeleton and earlier corrected paw weights. No new video,
Stage I, Stage II, spatial extraction, SkinTokens inference or cloud GPU ran.
The rejected dense animation supplies no fitting targets. Existing rig and skin
qualification failures remain in force.

The rig comes from `dog_actionmesh_hurdle_landing_rig/rig_data.npz`. A single
uniform scale and translation initialize it in recovery coordinates. Shape
observations come from the frozen independently decoded surfaces. Three exact
orthographic views support sparse anatomical annotation. The source images are
1156×917, not 512×512.

Agent-applied annotations identify pelvis, chest, head, nose, four paw centers
and tail tip where supported. Internal centers are explicitly inferred and
low-weight. Anatomical left/right is inferred from the ordered sequence, not
independently established. At frame 17, the source far hind paw and tail are
unknown; detached spatial front-paw fragments and the other uncertain spatial
hind paw are excluded. No target weight is assigned to an unknown point.

A single weak-perspective camera is fitted to source frame 0 using original
rest-model nose, paws and tail. Calibration RMS is 16.4 pixels, maximum 22.8.
It remains fixed for all five poses. This is an approximate projection model,
not a calibrated physical AI camera or recovered world trajectory.

Global pelvis translation and torso yaw are removed from the spatial landmarks
before using them as weak body-relative pose evidence. Source-image landmarks
guide body orientation. Thus the experiment does not assume the independent
shapes' world heading is calibrated. It does not establish a specific bug or
reflection error in ActionMesh's coordinates.

The optimizer adjusts root translation and bounded joint rotations while holding
bone lengths, hierarchy and skin weights fixed. Ears and terminal toe rotations
are held relative to their parents. Joint ranges are explicit case-specific
priors; they are not a validated anatomical limit model. Paw measurements are
means of selected real skinned vertices; internal body measurements use joints.

The first fit uses a 120-iteration root/body pass and a 320-iteration joint pass.
The source-image objective, weak body-relative 3D evidence, rotation prior and
small adjacent-pose regularizer are recorded in `fit-protocol.json`. This is a
fixed budget, not a convergence claim. The completed first fit is preserved.

## Failure exposed by the first fit, and bounded follow-up

The first fit keeps the dog connected and tracks point locations, but frame 18
turns the head away from the camera and the landing curls several paws. Point
centers alone do not constrain facing or foot orientation. This was new visual
evidence for one additional bounded correction, not an unchanged retry.

The `orientation/` candidate starts from that frozen first motion and runs one
320-iteration correction. It adds:

- A head-facing constraint because the front of the muzzle is visible in the
  reviewed source poses.
- Agent-classified toe directions in image space, with the hidden paw excluded.
- A soft upright-sole prior for frames 15, 18 and 19 only, where source paws
  appear roughly level. This is inferred posture, not measured floor contact.

The rig, weights, original source landmarks and shape evidence stay unchanged.
The first solver's source was reconstructed after adding the follow-up option;
its SHA256 exactly matches the original pre-fit protocol. Both executed solver
versions and both motions are retained. No further fitting sweep ran.

| Diagnostic | First fit | Orientation follow-up |
| --- | ---: | ---: |
| Source landmark p95 error | 38.96 px | 45.05 px |
| Frame-18 head forward direction toward camera | -0.851 | +0.825 |
| Final front-left sole-axis tilt | 124.4° | 65.8° |
| Final front-right sole-axis tilt | 59.9° | 3.9° |
| Final hind-left sole-axis tilt | 146.0° | 16.9° |
| Final hind-right sole-axis tilt | 64.0° | 5.5° |

These are fit-data and rig-axis diagnostics, not independent motion accuracy.
The orientation correction trades some positional error for better facing and
foot orientation. A 65.8-degree remaining front-paw tilt is still a failure.
The follow-up does not improve every deformation measurement: final hind-left
paw edges over twice rest length rise from 0.30% to 1.82%. Its connecting collar
has p95 stretch 1.64, 1.94% of edges over twice rest length and 0.67% collapsed
triangles. The final belly patch has 3.31% of edges over twice rest length.
These measurements agree with visible residual distortion and are not waived
by the better whole-body result.

## What was reviewed and verified

Agent review inspected all five native poses in the estimated source view,
opposite view and quarter view, plus the initial fit and final full-size
comparison. The same exported skin is shown unobscured and with its actual
parent/child joint hierarchy projected as an x-ray overlay. Existing blue dense
previews in diagnostic sheets retain their explicitly labeled previous camera;
they are not a calibrated same-camera comparison.

The actual Blender armature matches the numerical skin at native poses within
approximately 2e-7 original model units. The exported GLB has one skin, 31
joints, one 2/3-second action, zero morphs, and exact original texture pixels.
Original hierarchy, lengths and corrected skin are unchanged.

Two packaging failures are retained separately from motion fitting:

- An initial review import set scene FPS after importing the GLB, making sample
  times wrong. Set scene FPS before import. The failed renders and check remain
  under `failed-import-fps/`; fitted motion/export were unchanged.
- The first 96fps export exceeded the existing 1e-4 roundtrip bound (0.000199).
  The follow-up uses 192fps resampling, preserving its five native poses. At
  41 evaluation times/60fps, including time zero and intervening samples, the
  reimport error is 0.0000390 and bone-length variation 1.29e-7.

Export samples interpolate the fit; they add no source evidence. Blender
roundtrip is not target-engine qualification. No full sequence, held ending,
loop, world floor/contact, collision, rendered engine playback, independent
articulation probes or automatic landmark generalization is accepted.

## Workflow learning and artifacts

Anatomical constraints belong in recovery when unrestricted point displacement
fails. Evaluate position, orientation and visibility separately. A visible paw
center does not establish its toe direction, sole orientation or contact. A
fixed skeleton controls structure but cannot guarantee good binding or a correct
pose. Unknown limbs must retain explicit uncertainty.

This test's annotations provide the semantic information missing from earlier
tracking experiments. The result does not prove that an automatic detector can
supply it. Before extending this route, measure landmark identity/orientation
on a new held-out interval and isolate the remaining landing pose versus skin
failure on the same frozen rig. Do not rerun the GPU or promote defaults from
this one five-pose example. No additional experiment ran after this review.

Artifacts live in `experiments/out/dog_turn_hop_structure/`: frozen inputs and
protocol, three-view evidence, annotations, camera, first fit and failed import.
`orientation/` holds the selected diagnostic, actual `.blend` and `.glb`,
roundtrip/texture/geometry validation, hash-bound workflow review and comparisons.
Main comparison: AI video / actual skeleton overlay / unobscured original skin.
The 3× slow GIF repeats five samples for inspection; it is not a qualified loop.

TypeSafe's installed skill boundaries are retained: exact geometry checks stay
in code and visual acceptance is separate. No TypeSafe API judgment ran here.
User acceptance remains unrecorded.
