# Salvage jump and half-turn: first-output generalization test

The user authorized a standing jump with a 180-degree airborne turn, a two-foot
landing and a steady finish. Keep the existing Salvage conditioned SkinTokens
rig and geometric motion mapping. Preserve the liked roll and its ending-cleanup
candidate. This is novel-motion human-video reconstruction, not direct retargeting
of a known action. No new SkinTokens inference is planned.

One six-second Kling 3 Pro source reuses the previous human roll's standing final
frame. Review the full-body source for an actual airborne half-turn, opposite
landing direction, natural landing and a stable finish before full SAM inference.
The source camera remains an inferred fixed-camera prior. Budget: one source and,
if usable, one clip-camera full SAM run on the existing A100 with a 30-minute cap.
No source/parameter sweep. Stop at a rejected stage and retain evidence.

The roll's continuous support constraint is invalid during flight. Record the
observed flight interval before inference/position solving; gate support terms
off there without changing the previous numeric weights. This is explicit phase
validity, not an automatic phase detector or a pose repair. Initial/final stationary
intervals must also come from this source, not copied roll frame numbers. An
unchanged-path first transfer of raw recovery remains useful as a baseline.

Keep rotations/shape frozen through position processing. Inspect heading,
airborne height, landing and both sides on the recovered human before target
transfer. Preserve all failed bounds and separate technical completion, source
fidelity, human motion, character contacts, ending, skin and export decisions.
No ending smoother or action-specific pose repair before reviewing the first
character result. A raw or diagnostic export is not workflow-default acceptance.

Case: `experiments/out/sam_body4d/human-jump-turn/`.
Current stage: source generation submitted; source and downstream quality unknown.

## Source rejection and one evidence-based revision

The six-second source performs an airborne half-turn, then an extra spinning
jump before standing. It is rejected for the single-jump contract and preserved
in `human-jump-turn-source-rejected/`, without GPU recovery. One explicitly
recorded source-only revision shortens the clip to four seconds and requests
planted feet throughout the final two seconds. This changes temporal conditioning,
not the downstream solver. No further source sweep if this still fails.

## Source revision blocked by provider balance

Fal rejected the four-second source before creating a generation job: HTTP 403,
“User is locked. Reason: Exhausted balance.” Storage upload was also denied; the
documented inline-image transport reached submission but received the explicit
balance rejection. No retry loop or additional generation job. Its exact prompt,
reference and rejection receipt are saved in `human-jump-turn-stick-source/`.

The original two-jump source remains available at
`human-jump-turn-source-rejected/input.mp4` (SHA
`59e4a4e3be38baff3a941c625635c1dea035486e2fb3834d46e73b2e8cd9d9f5`).
Its rejection is specific to the one-jump contract, not an assertion that it
cannot be reconstructed. User choice is pending on using it as a two-jump test
or retaining the single-jump goal. No SAM inference or target animation ran.
The existing A100 was verified stopped before source generation. Existing
execution/measurement/transfer/render scripts accept the new case, but their
new case branches are not end-to-end validated. No solver/skin math changed.

## User-selected two-jump test

The user explicitly selected the saved two-jump clip. Its one-jump rejection
remains immutable; `human-jump-turn/` stages the exact source with a new
hash-bound two-jump review. Dense action frames 58–102 and the full sequence
show two airborne intervals and a final opposite-facing stand. Ground-support
exclusions and stationary phases are recorded before inference. Exact 3D turn
angles, far limbs and physical contact remain unknown. One full clip-camera
SAM run is now authorized on the existing A100, retaining the 30-minute cap.
No source regeneration or new SkinTokens.

### Position stage fixed before recovery inspection

`position-trial-plan.json` freezes the previous numeric weights and absolute
image/translation/depth/support gates, with support terms disabled during the
reviewed airborne/ambiguous intervals. The old roll's relative 70% depth reduction
is reported for comparison rather than required of an already-stable new source.
This distinction is recorded before inspecting the new recovery, not chosen after
a failed fit. One fit and its deterministic image-feasible amplitude backoff are
allowed. No articulated pose changes. A synthetic flight control preserves known
root position within 0.001625 units, and default all-supported behavior exactly
matches the frozen previous solver. These controls do not qualify real-video
phases or world geometry. The saved known-run transfer also reproduces exactly.

## Two-jump GPU and first character result

Full SAM-Body4D recovered 145/145 finite frames at 24 FPS with no missing body
frames. Focal length is constant at 1975.8683 px; body shape/scale parameters
remain constant. Five amodal-segmentation calls and zero RGB-completion calls
ran. The A100 session lasted 914.29 seconds (15.24 minutes) and is stopped.
Model loading took 238.92 seconds. No new source or SkinTokens inference ran.

The raw human retains both jumps, facing changes and upright finish in sampled
two-view inspection. Maximum raw camera-depth step is 0.249301 native units at
frame 85. The fixed position fit lowers it to 0.036566 but exceeds the 10px
projection bound (13.716px, keypoint 19 on the right foot, also frame 85). Its
global image-feasible backoff retains 72.13% strength: max depth step 0.093865
(62.35% reduction), p95 image shift 1.948px and max 9.990px. Mean held-out mask
IoU improves from 0.853525 to 0.855297. Both inferred airborne envelope peaks
are essentially unchanged (0.258 and 0.606 native units). All body pose/shape
arrays are bit-identical; only camera translation and its projected points change.

The bounded result **fails** the frozen 0.05 depth-step limit. The unbounded
image failure and bounded stability failure remain recorded. It was transferred
as a diagnostic first-result illustration, not accepted motion or a promoted
default. The recognizable body action justified seeing the result on the user's
character; this does not override the failed stability gate. The right-foot
projection preservation limit is binding at the second spin. These points are
SAM predictions, not independent observed landmarks; future diagnosis should
check foot evidence/depth uncertainty before changing their weight or bounds.

Salvage uses the original 22-bone ConditionedRig, existing skin/materials and
unchanged geometric mapping. Target scale is 0.317940. Native joint bake error
is at most 2.009e-7; integer-frame mesh minimum Z is -5.954e-8. Maximum unilateral
floor lift is 0.014509, with maximum frame step 0.010511. The earlier roll needed
0.232125 maximum lift, but this is a different action, not an isolated quality
comparison. Known-run transfer arrays and the liked roll's preview/animation
hashes remain exactly unchanged. No joint/ending smoothing or skin repair.

The native .blend was reloaded: 145 frames at 24 FPS, 22 bones, real armature
modifier, quaternion sign continuity and linear key interpolation. Minimum
local consecutive quaternion dot is 0.833348. Half-frame surface checks expose
a small penetration of 0.000617 at Blender frame 75.5, so between-frame floor
clearance is not accepted. No engine export, collision or deformation acceptance.

Deliverables under `experiments/out/salvage_sam_jump_turn/`:
`comparison.mp4` (source/human/rigged Salvage from two views),
`transfer-before-after.mp4`, and `salvage-jump-turn.blend`. Native video timing
and frame counts are verified. `workflow-review.json` binds exact artifact hashes,
records sampled visual review and leaves quality/user acceptance pending.
This is a partial generalization result: the action transfers, while depth
stability remains a failed check requiring separate diagnosis.

## User-requested opening cleanup and readable human preview

The user reported opening stutter and white-on-white recovered-human rendering.
A separate candidate in `experiments/out/salvage_sam_jump_opening_cleanup/`
preserves all baseline hashes. A single fixed five-sample Gaussian local-rotation
and root filter uses 70% strength through frame64, smoothly fading to zero at72.
Samples72 onward are exactly unchanged. This is after target transfer, with no
new GPU inference, rigging or skin edits. The human recovery motion is unchanged.

Opening angular-acceleration RMS drops 52%; first-takeoff RMS drops 55%.
The worst first-takeoff rotation step falls from96.60 to48.17 degrees. Max local
pose change is33.87 degrees, surface displacement0.13358 native units and root
change0.006935; the predefined bounds pass, with no additional floor lift.
These measurements indicate less jitter, not guaranteed source fidelity. Dense
before/after samples retain the initial stance and jump sequence, with a less
severe arm reversal. User playback acceptance remains pending.

The shared human renderer now connects its blue color to the Principled shader;
previously it changed only viewport diffuse color. The blue-human preview uses
identical saved geometry and exact previous cameras. Native comparison timing
is145 frames at24FPS. `opening-before-after.mp4` covers the first75 frames.
The new native asset is `salvage-jump-opening-cleanup.blend`.

Native bake max joint error is2.01e-7. The modified opening clears the floor at
half-frame samples (minimumZ0.000380). The full-clip inherited penetration at
Blender75.5 remains -0.000617, and second-spin depth stability still fails.
Source/target keyframes were visually inspected; no full playback, contact,
self-collision, skin, engine-export or user acceptance is claimed. Exact hashes,
checks and limitations are recorded in the candidate's `workflow-review.json`.

## Remaining-stutter diagnosis after user review

User feedback on the opening-cleanup preview: “There's still a bit of stutter.”
The candidate remains unfinished; its numeric pass does not establish acceptance.
`experiments/diagnose_sam_jump_stutter.py` records a read-only, hash-bound audit in
`experiments/out/salvage_sam_jump_stutter_diagnosis/diagnosis.json`.

The remaining maximum forearm rotation step is84.52 degrees at frame80 (3.33s),
after the opening filter has faded out. Its recovered-human elbow-to-wrist
direction already changes81.19 degrees. Across the clip, forearm direction-step
magnitudes in raw human predictions and direct target transfer agree within
0.004 degrees. Thus a major component precedes target decoding/skinning; axial
twist adds further changes, but does not explain the directional jumps alone.
The opening still has a6.50-degree one-frame forearm change, and the later ending
has21.66 degrees. Large steps are diagnostic signals, not proof that all fast
movement should be removed.

Recommended next bounded experiment: stabilize articulated human motion across
time after GPU recovery and before character transfer, using source agreement
and uncertainty to resist brief arm reversals while preserving takeoff, turning
and landing timing. Treat arms separately from root/depth and planted-foot
constraints. Compare against this preview without stacking another blanket target
filter. A new GPU run is unnecessary for that test. Second-spin depth remains a
separate failed constraint. No additional repair or acceptance is claimed here.

## Temporal arm fit: measured improvement, rejected fidelity

The user authorized the proposed pre-transfer temporal trial. One fit per arm
uses torso-relative unit segment directions with constant median human lengths,
3D recovery fidelity (sigma0.08), projected recovery fidelity (sigma12px), and
endpoint acceleration (sigma0.04). Data weights come from raw temporal innovation,
clipped to[0.25,1]. These are uncertainty heuristics, not model confidence or
independent tracked source observations. Root, head, torso and leg samples are
exactly the previous opening-cleanup candidate. Target arm smoothing is replaced
with newly decoded fitted arms; no new GPU, source generation or skin changes.

Artifacts: `experiments/out/salvage_sam_jump_temporal_arms/`. Numeric fitting
completed before a NumPy-boolean JSON serialization failure. The completed files
were preserved in `serialization-recovery/`; the same solve repeated after a
scalar conversion fix produced bit-identical arrays. No parameter sweep occurred.

Arm angular-acceleration RMS falls0.189298→0.099256 (47.57%), but maximum rotation
step barely changes84.52→83.14 degrees. Recovered projection displacement peaks
at67.96px (35px limit), with p9520.71px (18px limit). Human joint displacement
peaks0.38267 (0.25 limit), target surface displacement0.28081 (0.18 limit), and
rotation change96.99degrees (65 limit). The trial is **rejected**. These projection
limits preserve SAM predictions, not verified 2D truth; sampled source comparison
also shows weakened overhead arm poses at takeoff, especially frames61 and80.

Both target views were rendered at145frames/24FPS on the same cameras. The
comparison labels the candidate's failed fidelity checks. Sampled visual review
covers13,59,61,64,72,74,77,80,85,95,114,144. No full-playback user approval or
collision/skin/engine acceptance. The previous preview remains current.

The new candidate's largest snap is right forearm frame78: total83.14degrees,
with only23.11degrees of direction change and80.43degrees of residual axial twist.
This is new evidence that joint smoothing alone does not ensure stable decoded
orientation. Next isolate a temporally continuous swing/twist decoder on frozen
joint trajectories, including exact-joint and rotating-character controls, before
another upstream fit. Stronger blanket smoothing would not address that failure.
The existing second-spin root/depth failure remains separate.

## Forearm rotation continuity with frozen joints

The user authorized the rotation-continuity repair. The active baseline is the
previous opening-cleanup animation, not the rejected temporal arm fit. A new
opt-in `animagic/rotation_continuity.py` separates axial roll from forearm direction
in a torso-relative parallel-transport frame. One bounded scalar least-squares
solve penalizes roll acceleration (strength4), limits each change to30degrees,
and preserves endpoint orientations. Forearm correction carries the existing
relative hand orientation. Every joint sample and all non-forearm/hand rotations
stay fixed; no inference, rig or skin change.

Three controls pass: constant roll velocity during a full body turn, a twist
spike with unchanged segment direction and bounded correction, and covariance
under whole-sequence rotation. A test-fixture fix supplies explicit single-axis
Euler dimensions required by the installed SciPy. Candidate report serialization
also needed NumPy-boolean conversion; the preserved numerical outputs were
repeated with identical arrays after that reporting fix, without parameter changes.

`experiments/out/salvage_sam_jump_twist_continuity/` contains the candidate,
`comparison.mp4` with the blue recovered human, `before-after.mp4`, and
`salvage-jump-twist-continuity.blend`. Left/right axial-roll acceleration RMS drops
55.34%/68.80%. Maximum skin displacement is0.035205 native units, below the0.06
bound; maximum rotation adjustment is30degrees. FK joint error is1.61e-15.
All frozen numeric gates pass. Both fixed views were inspected at samples
0,13,59,61,72,76,78,79,80,85,95,114,144: original reaches and poses remain,
with changed forearm/hand roll and no obvious new collapse at those samples.
This is sampled visual inspection, not full-playback or user acceptance.

The native .blend reload preserves integer joint positions within3.04e-7.
Half-frame joint positions differ by up to0.005929 due to changed quaternion
interpolation; exact positional preservation is a sampled-frame claim, not a
continuous-time claim. Floor samples are unchanged, including the pre-existing
-0.000617 penetration. No engine/contact/self-collision qualification.

This addresses axial twist, not the still-large recovered arm-direction changes:
maximum forearm rotation step falls only84.52→81.23degrees. The second-spin depth
failure also remains. Do not claim the complete stutter problem solved or promote
this opt-in method as a general default. Hash-bound review records numeric,
sampled visual and pending user decisions separately.
