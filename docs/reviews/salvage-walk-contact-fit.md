# Salvage walk: coupled legs, sole contact and pelvis reachability

The new candidate substantially improves grounding and near-foot source alignment.
It retains the head/arm orientations and upper-body relative pose, with a small
shared translation to follow the adjusted pelvis. Far-foot image alignment and
one crotch seam regress, so this is retained as a contact improvement rather than
an approved complete animation or a promoted pipeline default.

## Intent and provenance

Continue the same five-second AI-video walking reconstruction on the Salvage
character. Baseline: `experiments/out/salvage_walk_arm_clearance/candidate.npz`.
Candidate and review artifacts: `experiments/out/salvage_walk_contact_fit/`.
The original conditioned SkinTokens rig and pose-aware compressed weights are
unchanged. This trial uses local CPU fitting, existing video and Blender renders.
No new SkinTokens, GPU model, fal generation or 17-pose memory inference ran.
It belongs after inferred-motion recovery, before motion/deformation approval.

The frozen protocol records the hypothesis and input hashes before fitting.
The user preferred the arms and rejected the preceding foot behavior; no user
acceptance of this candidate is inferred. Source duration and in-place intent
are preserved. This is a one-shot diagnostic, with no loop closure or engine export.

## Evidence, assumptions and controlled change

Near red-toe and far cyan-toe components are detected in a manually checked lower
image band. A 16-frame montage was inspected. Means of these visible regions
approximate dominant-toe surface centroids; partial visibility and generated color
identity remain uncertain. Near coverage is 64 frames; far coverage is 55.
Model frame modulo four equal to two is excluded from fitting: 16 near and 13 far
samples. These same-video checks are not independent 3D validation.

Source-frame swing windows are inferred by the agent from the source:
L 16–32, 54–72, 94–105; R 34–54, 74–94. They are approximate action priors, not measured
contacts. The stance complement, a .025-unit sinusoidal swing-clearance target
and small swing heel/toe roll are imposed. Source observations guide horizontal
placement and compete with those priors. Omitted/hidden observations add no target.

The original tilted pelvis puts the L hip as high as .360, above the .254 leg's
reach to a neutral ankle at .078. Therefore freezing every upper-body world
position would conflict with flat support. The trial levels the pelvis lateral
axis, fits a small root-height adjustment, and translates all upper-body joint
positions together through the waist. Upper-body global rotations and relative
positions remain unchanged. The root height changes by −.01332 to +.00250 units;
maximum shared upper-body translation is .01892 units. This is not an unchanged
world-space head trajectory.

Each leg has a sagittal hip/knee model, small hip abduction and global foot pitch;
toe rotation follows the foot. Foot yaw and roll are neutral priors for straight
walking. Bone lengths remain exact. Twenty-five cubic B-spline coefficients per
DOF give a smooth trajectory. A single 700-step Adam fit combines source toe
projection, actual sampled sole height, floor penetration, pitch priors, belt
residual and regularization. No parameter sweep or skin-strain objective ran.

The floor is the rest-mesh bottom. One fitted shared positive-Y belt speed,
.30274 rig units/s, ramps up and down over the inferred walking interval. Interior
stance material-point velocity is compared with this belt. It is an inferred
in-place model, not known actor travel or measured no-slip truth.

## Results and regressions

All distances below are rig units. Source errors are native-image pixels.

| Measurement | Baseline L | Candidate L | Baseline R | Candidate R |
| --- | ---: | ---: | ---: | ---: |
| Worst floor height | −.01132 | −.000233 | −.05558 | −.000138 |
| Frames more than .005 below floor | 5 | 0 | 49 | 0 |
| Mean absolute stance floor gap | .01582 | .000476 | .03400 | .000216 |
| Maximum absolute stance floor gap | .03550 | .002242 | .05558 | .000921 |
| Mean stance sole tilt | 12.56° | 5.86° | 36.84° | 2.77° |
| Maximum stance sole tilt | 34.34° | 19.98° | 52.11° | 11.73° |
| Peak swing clearance | .02614 | .02575 | .02221 | .02462 |
| Mean material-point belt residual | .17279 | .03901 | .18720 | .02991 |
| Excluded-frame toe error mean | 24.86 | 13.84 | 20.57 | 35.08 |
| Excluded-frame toe error maximum | 48.75 | 38.38 | 41.21 | 48.95 |
| Internal boot edge stretch max | 1.311 | 1.348 | 1.361 | 1.230 |
| Leg-region edge stretch max | 2.793 | 3.834 | 3.544 | 3.834 |
| Leg-region edge stretch p99 | 1.438 | 1.468 | 1.597 | 1.462 |

Contact and near-foot agreement improve, but far-toe agreement worsens. Its mean
signed residual is approximately +2px horizontal and −30px vertical: the fitted
far toe projects higher than the visible source region. This does not establish
whether source geometry, camera/depth, correspondence or the imposed gait prior
is responsible. Do not restore below-floor motion to chase that image residual.

The worst stretch is edge 510–512 at frame 14, shared by L/R thigh regions near
the crotch. Its rest length is .0043945 and it stretches to 3.834×. This shared edge
is not two independent failures. The binding remains unqualified; lowering the
motion objective through skin-strain suppression would hide a separate problem.

## Validation and visual review

Global upper-body rotation difference is zero; upper-body relative joint-position
error is below 6e−17. All bone-length errors are below 2e−16, rotation orthogonality
error below 5e−15. Blender joint-head parity is checked at every rendered frame.
Baseline images are byte-verified copies of the preceding candidate's renders.

Four subdivisions per interval, using local-rotation SLERP and root-linear
interpolation followed by FK, give 253 samples. Full boot meshes remain above
−.000289 units, with no samples below −.005. Sampled key positions reproduce the
saved motion within 4e−16. This tests that interpolation model; it is not a
Blender export roundtrip or target-engine playback qualification.

Codex agent, 2026-09-12, inspected source/before/after phase sheets, the alternate
camera view and a dense 16-phase foot closeup. The candidate has clearer plants,
more level boot support and retained alternating lift. The preserved upper body
still has prior arm/torso limitations. Normal and half-speed videos are packaged
and fully decoded for media integrity. Continuous realtime playback, full-body
collision, independent challenge poses and engine behavior were not reviewed.

| Stage | Decision | Reason |
| --- | --- | --- |
| Intent / rig | needs_review | Existing target and unqualified binding reused. |
| Source / visibility | needs_review | Partial far toe, inferred phase boundaries, unknown depth. |
| Whole-body motion | needs_review | Contact improves; far-source discrepancy and prior upper-body issues remain. |
| Contacts / timing | needs_review | Numeric support improved under assumed phases/belt; independent contact truth absent. |
| Deformation | needs_review | Local boot/crotch regressions; no new skin or challenge-pose qualification. |
| Ending / loop | not_checked | No exact end-hold or loop qualification. |
| Export / engine | not_checked | NPZ motion and diagnostic videos only. |

Technical representation/preservation checks pass; overall status is
`needs_review`, approved export is false. `review-hashes.json` binds this record
to the exact candidate, scripts and evidence. Prior rejected foot motion remains
preserved. No default or shared pipeline configuration changed.

## Reproduction and next evidence

Run `observe_salvage_walk_toes.py`, `salvage_walk_contact_fit.py`,
`render_salvage_walk_contact_fit.py` in Blender, `review_salvage_walk_contact_fit.py`,
`package_salvage_walk_contact_closeup.py`, and `audit_salvage_walk_contact_fit.py`.
Python steps use the repo `.venv/bin/python`. Observation and fit scripts preserve
completed outputs and refuse to overwrite them.

Before another motion fit, test the far-toe correspondence/camera disagreement and
source support boundaries. For skin repair, freeze this candidate separately and
inspect the identified crotch seam plus independent articulation poses. Do not
claim the pose bank was used or that adding static poses alone supplies contacts.
