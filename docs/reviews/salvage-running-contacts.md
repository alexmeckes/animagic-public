# Review record: Salvage deckhand / running / contact prior

Recorded 2026-09-10 from the saved experiment evidence. This records existing
results; no new animation fit, generation or visual approval occurred during the
workflow documentation update. Follow the [animation workflow](../animation-workflow.md).

## Intent and provenance

- Target: the Salvage deckhand, energetic in-place run, eventual loop delivery.
- Candidate: [skeleton_running_contacts](../../experiments/out/salvage_run_pilot/skeleton_running_contacts/).
  Motion SHA256: `4c610a95060b63b2751da9e32aa0ec394e2b02e4f73bfccb1eb7d7fd3bd6a133`.
- Baseline: [skeleton_posture](../../experiments/out/salvage_run_pilot/skeleton_posture/).
  Motion SHA256: `f5c087bc67792e9e790c244842fcaf80960ef06fb3bb7e2ee1b5a34d3129b172`.
- Rig SHA256: `b53addb1e9fcdc4032ba16fa700b3ae651f223133a5c91418e6670f788bb1270`.
- Source frames 84–167, 24 FPS; model-space units, physical scale uncalibrated.
- Input/script hashes: [result.json](../../experiments/out/salvage_run_pilot/skeleton_running_contacts/result.json).
  Saved artifact hashes: [review_manifest.json](../../experiments/out/salvage_run_pilot/skeleton_running_contacts/review_manifest.json).
- Camera and source-video hashes were not included in the original fit report.
  Their provenance is incomplete; do not infer historical input hashes from
  today's files. Capture them with the next controlled trial.

## Evidence and assumptions

| Region or behavior | Observed/reconstructed evidence | Prior or unknown |
| --- | --- | --- |
| Near limbs | Accepted rigid-region point tracks; held-out point identities | Regions depend on rig weights; depth remains ambiguous |
| Far limbs | Right foot tracks, sparse calf evidence | No accepted right-arm or directly owned right-thigh observations; right arm inferred |
| Torso | Source projections and skeleton orientation diagnostics | Lateral posture centering is imposed; intended rig asymmetry unresolved |
| Contacts and cadence | Seed foot excursions yield 27.2-frame cadence | Equal alternate supports, 36% duty, flight clearance, floor and backward belt speed are assumptions |
| Source action | Repeated leg motion; source/candidate review images exist | Complete source-action acceptance is not recorded; apparent facing variation and arm conflict remain |

## Trial and outcome

Hypothesis: action-specific support/flight, posture and coordination constraints
can improve 3D running behavior that a projection fit leaves unresolved. Inputs
were fixed to the previous skeleton experiment; two bounded 360-step trials
were saved. The first used ankle velocity. The second tested material-point
contact velocity with stronger weighting after surface diagnostics exposed slip.
This is a bundled prior test, not an attribution of every improvement to one term.

The candidate has six 0.125-second flight intervals, maximum upper-chest tilt in its own heading
0.59° (not a whole-body measurement; see the correction below), and lower contact speed mismatch under the assumed belt model. Left-hand
held-out source error worsens from 8.62 to 26.77 px; right-foot error worsens from
3.33 to 7.00 px. Exact figures and tradeoffs are in
[the experiment report](../salvage-running-prior.md) and
[running_comparison.json](../../experiments/out/salvage_run_pilot/skeleton_running_contacts/running_comparison.json).

## Stage decisions

All entries below were recorded by Codex on 2026-09-10. Prior sheet inspection
supports the recorded observations; it does not establish full animation acceptance.

| Stage | Decision | Evidence and reason |
| --- | --- | --- |
| Intent and rig preflight | needs_review | Prepared rig used; unequal upper-arm lengths remain unexplained |
| Source action and visibility | needs_review | Coverage documented; hidden arm, depth and source fidelity conflict unresolved |
| Whole-body skeleton motion | needs_review | Front/side six-phase sheets inspected; improvement observed, no final visual acceptance |
| Surface contacts and temporal behavior | needs_review | Better diagnostics; inferred schedule, no subframe contact or dynamics qualification |
| Deformation and challenge poses | needs_review | User-requested mesh preview completed; leg strain and floor penetration fail; independent challenge poses remain untested |
| Loop seam or ending | not_checked | No closure imposed or validated |
| Export and target-engine playback | needs_review | Diagnostic GLB export/reimport passes; target-engine and subframe playback remain untested |

## Completion and history

- Technical evidence: fixed bone lengths, BVH roundtrip and video decoding
  verified; seven focused cadence/arm-frame tests passed in the experiment.
  This is not a full technical export pass.
- Visual/action decision: pending. User has not accepted this motion candidate.
- Delivery decision: pending; no approved character animation.
- Generalization: unproven. No controlled truth comparison for this prior yet.
- Preserve the user's rejection of the earlier `conditioned_run_final` result.
  Its numeric success is not transferable to this different motion, and this
  candidate's improvements do not clear that rejection.
- Next step: verify availability of trusted motion on this character and define
  a frozen observation-hiding comparison. If unavailable, record the gap and use
  existing reference controls as supporting evidence. Keep Salvage as the active
  target; do not initiate a new generated model as a substitute.
- No input or artifact changed in this documentation update; existing evidence
  remains reusable within its stated scope. Future edits follow the workflow's
  dependency-based invalidation rules.

## Follow-up: requested combined mesh preview

The user explicitly requested the new motion on the character mesh. A diagnostic
assembly is saved in [running_mesh_preview](../../experiments/out/salvage_run_pilot/running_mesh_preview/).
The BVH is byte-identical to this candidate; the existing repaired, lined-cuff
mesh from `conditioned_run_final` is reused without new skin fitting. All 45
bones map, and rest heads agree within 0.000001 model units. Existing cuff
material values are restored after Blender's unlit-material roundtrip changes;
the neutral mesh payload is preserved. Input hashes remain unchanged.

Front, side and opposite-side videos show the actual reimported GLB at 24 FPS.
Six-phase sheets and selected worst-frame stills were inspected. The GLB
roundtrip maximum vertex error is 0.0000882% of rest diagonal, below the 0.01%
technical threshold. This confirms transfer, not animation or deformation quality.
The existing repaired skin produces peak leg-region edge strain of 77.4%/98.2%
and floor penetration up to 2.15% of rest diagonal with the fuller motion. Boot
distortion is visible in the inspected poses. These failures remain exposed.

Shared slip checks assume world contacts and are not qualified for this in-place
take's inferred belt speed. Playback intent is deliberately unspecified for the
unclosed diagnostic excerpt; the report's playback failure is expected. No new
motion optimization, ground lift, forced loop, skin repair or engine integration
was performed. The full character result remains pending visual/deformation
review; this preview does not confer acceptance on the earlier rejected run.

Evidence: [preview manifest](../../experiments/out/salvage_run_pilot/running_mesh_preview/preview_manifest.json),
[technical report](../../experiments/out/salvage_run_pilot/running_mesh_preview/quality/report.json),
and [front/side video](../../experiments/out/salvage_run_pilot/running_mesh_preview/review/mesh_review.mp4).

## Follow-up: independent run control

The user rejected the combined mesh preview as still looking bad and authorized
a trusted-run comparison. The [independent control experiment](../salvage-independent-run-control.md)
is now complete with identical skin and cameras. The Mixamo/Three.js run supplies
independent motion; retargeted limb directions and export transfer are verified.
It is not certified ground-truth motion for this deckhand.

The faster, deeper run still damages boots/cuffs. Existing binding contributes,
while reconstruction timing and recovery differ substantially from the reference.
Both candidates remain unapproved; the previously pending mesh preview is now
explicitly user-rejected. No technical rerun clears that rejection. Next is
fixed-motion rig/binding diagnosis using both motions and separate challenge poses.


## Follow-up: user-requested whole-body lean repair

On 2026-09-10, the user requested repair of the persistent sideways lean. The
[whole-body posture trial](../salvage-whole-body-posture.md) completes one 360-step
refit on the same rig/skin, tracks, cameras and frozen contact schedule. New motion
SHA256: `2cfabac54e97c3a08fb70e10ba06403f1b827563f7ab523889085e714a3e9b84`.
New GLB SHA256: `7e25be5cbe672e1173a958dc398c82c09f0bd660edd3226e5093c62cefa1ccf0`.

The earlier “torso 0.59°” measurement covered only Spine02 in its own heading;
it failed to expose lower-body lean. Common-frame pelvis median lateral lean
now changes from -7.78° to -0.86°, and reimported mesh pelvis–chest peak lateral
lean from 16.80° to 3.04°. Six flight intervals remain. Far-foot held-out error
regresses from 7.00 to 10.18 px. This conflict remains documented.

Codex inspected matched before/after and three-view sheets: lateral bias is
visibly reduced, forward pitch retained, boot/cuff damage still present. Ten
focused tests and video decoding pass; export transfer is verified. Whole-body
motion remains `needs_review`; deformation remains `needs_review` with technical
failures; loop and target-engine playback remain unqualified. The user has not
accepted this new candidate. Previous rejection records remain unchanged.

Evidence and hashes: [posture fix manifest](../../experiments/out/salvage_run_pilot/whole_body_mesh_preview/posture_fix_manifest.json).
Next unresolved layer is fixed-motion binding/rig diagnosis using the saved
reconstruction, independent run control and separate challenge poses; no further
posture search or shared-default promotion is justified by this trial alone.

## Follow-up: shared pipeline implementation and original-input restart

The user requested implementing the workflow changes and testing again from the
starting character. The [shared pipeline restart](../pipeline-restart.md) now has
completed original-rig qualification, numerical observed/gap/absent controls,
and two complete source replays from neutral with original skin and cached tracks.
No repaired skin or previously recovered motion seeds the source replays.

Both new outputs are visually rejected by Codex: more centered posture does not
resolve the far arm's near-rest pose or leg deformation. The profile also regresses
known-motion recovery, so it is not promoted to shared defaults. This supersedes
neither the user's earlier rejections nor the separate posture-improvement evidence.

Active evidence: [restart completion](../../experiments/out/salvage_pipeline_restart/completion.json),
[baseline workflow record](../../experiments/out/salvage_pipeline_restart/replay_baseline/workflow.json),
[profile workflow record](../../experiments/out/salvage_pipeline_restart/replay_profile/workflow.json).
The software qualification/review changes are implemented; a good character run
and general hidden-limb recovery remain unresolved.

## Follow-up: cyclic hidden-limb completion, 2026-09-11

The user requested the next substantive pipeline improvement. The
[completion trial](../salvage-cyclic-completion.md) now implements and tests an
opt-in saved-motion completion stage on the same original character. Known-motion
leg-gap, absent-leg and absent-arm vertex errors improve by 5.1%, 19.9% and 8.2%.
Observed transforms are frozen; missing intervals join observed boundary motion.

The final source candidate fills the far arm and 16 leg-gap frames. Codex rejects
its motion/visual result: the far arm inherits the observed arm's spread posture.
Boot distortion persists and far-leg strain regresses from 127.04% to 138.42%.
The acceleration regression from the first insertion trial is repaired, but that
does not approve deformation. Earlier user and agent rejections remain intact.
No user acceptance, seamless loop, engine check or cross-character generalization
is claimed. All 133 tests pass; exact export transfer and three fixed-camera
previews are available. Final source evidence is
`experiments/out/salvage_motion_prior/source_completion/anchored/` and
`source_completion/anchored_review/`. Next isolate the visible arm's incorrect
3D reconstruction, then reevaluate completion and fixed-motion binding.

## Follow-up: direct retargeting on a fresh humanoid rig

The user authorized trying qualified-rig/direct-3D-motion generation. The
[direct-run experiment](../salvage-direct-run.md) preserves original surface and
texture pixels, creates an explicit symmetric 23-bone rig, tests fresh heat
binding plus one anatomical correction, and directly transfers the saved Soldier
Run. Native cadence is 0.7 seconds; no reconstruction optimizer participates.

Codex sees a substantially clearer running action and inward arm swing, but rig
qualification fails. Crotch support still stretches severely under the run;
acceleration also fails. The correction worsens some source-run strain. Thus the
candidate is rejected for deformation and remains unapproved overall. This is
not evidence of a first-attempt production-ready rig. Earlier user rejections
remain controlling for their unchanged artifacts.

Current artifact: `experiments/out/salvage_direct_run/anatomical/run/retained_mesh/animated.glb`.
Comparison: `experiments/out/salvage_direct_run/review/comparison.mp4`.
Next fix the lower-body binding/geometry with this direct motion frozen; evaluate
independent poses before further motion work. No engine or generalization claim.

## Controlled SkinTokens deckhand test

The user authorized one GPU SkinTokens prediction on the same prepared deckhand
surface (9706 vertices), followed by fixed direct-source running and independent
articulation probes. This is explicitly the learned-rig path; the preceding
23-bone heat-bound trial remains a separate control. One seed (20260911), no
quality-based resampling. Preserve raw dense weights and paired raw/postprocess,
native/transfer exports before attributing defects to compression or transfer.

Protocol: `experiments/out/salvage_skintokens_plan.json`; prediction artifacts:
`experiments/out/salvage_skintokens/`. Predicted anatomy, deformation, export and
visual reviews are pending; no production acceptance or generalization claimed.

The [controlled SkinTokens test](../salvage-skintokens-test.md) is now complete:
one actual GPU prediction, 52 joints, normalized dense/top-four controls, fixed
source running and 21 independent probes. Raw dense binding already fails; four
weights worsen one boot. Ordinary postprocessing breaks 758 seam groups, and
upstream transfer substitutes another coincident copy's weights on 873 rows.
Verified triangle/corner transfer reduces the postprocessed run's maximum strain
from 2019.09% to 575.48%, but does not qualify it. Final textured candidates pass
export roundtrip and retain original texture pixels; both remain rejected for
deformation. No engine, subframe or generalization acceptance. GPU is stopped.
Hash-bound results and Codex visual review are in
`experiments/out/salvage_skintokens/completion.json`; actual previews are in
`textured_comparison.mp4`. Next test seam-aware processing and local compression
quality using the saved prediction, rather than generating another rig.

## Follow-up: seam-aware processing and calibrated four-weight compression

The user authorized the next bounded test on the same saved SkinTokens deckhand
prediction. No new rig or motion prediction is allowed. The seam-aware processor
joins only edge-supported coincident copies on a rigging surface and maps weights
back to the original render rows. Ordinary postprocessing is rerun as a control
with the same voxel coordinates. Separately, four-weight compression fits generic
single-joint +/-20-degree calibration poses, keeping the saved run and 21 challenge
poses entirely for evaluation. Raw and seam-processed dense targets are kept
separate; compression may not claim to repair an already-bad dense bind.

Evidence: `experiments/out/salvage_skintokens_seams/`. Results below. Original
SkinTokens variants, skeleton, evaluation regions, motion and prior rejection
remain intact.

The [seam/compression test](../salvage-seam-compression.md) is now complete. The
ordinary control exactly reproduced the saved postprocessor. Seam-aware processing
eliminates disagreement/separation across all 3,299 tested seam groups and improves
both boot regions, but dense crotch/upper-body strain still fails. Calibrated
compression better preserves the seam-dense target on the held-out run and poses.
On raw weights, however, the running boot improves while an independent knee-bend
strain regresses from 155.85% to 175.46%. No default is promoted; all new candidates
remain rejected for deformation. GPU stopped, zero new predictions. Hash-bound
review evidence is in `experiments/out/salvage_skintokens_seams/completion.json`.

## Dense binding before animation: anchored surface trial

The user authorized another repair and asked how to improve GPU output from the
start. [Stage placement and results](../skintokens-rig-stage.md) now distinguish
pre-inference preparation and skeleton conditioning from post-prediction repairs.
Current production does not enable the experimental voxel processor.

One action-independent screened harmonic solve uses the same saved normalized
raw prediction, fixed high-dominance anchors and authorized surface groups.
No GPU, new prediction or motion edit. Source action, skeleton, regions and all
21 challenge poses stay frozen. Dense whole-run peak improves 311.58% -> 145.73%
and independent peak 154.65% -> 80.88%, but arm p95 regresses; top-four export
worsens arm peak to 189.05%. Both candidates fail the frozen non-regression rule.
No default is promoted and no user acceptance is inferred. Original rejections
remain intact. Artifacts and hash-bound review:
`experiments/out/salvage_dense_bind/completion.json`; actual two-camera comparison:
`experiments/out/salvage_dense_bind/comparison.mp4`. Next prioritize a separately
controlled skeleton-conditioned inference test over more smoothing. The existing
option has not yet been validated on this deckhand.

## Skeleton-conditioned SkinTokens experiment

The user authorized the upstream test. The input is the same deckhand surface
with the declared 23-bone skeleton from `salvage_direct_run/heat_islands/rigged.glb`.
That skeleton also underlies the anatomical direct-run variant; its existing bind
is not certified. One conditioned prediction, seed 20260911, no voxel processing
or smoothing. Capture the actual skeleton tokens entering generation, decoded
conditioning joints, preprocessing and raw dense weights. Compare skeleton
preservation before transferring the saved source action. The older unconditional
52-bone result is supporting context, not a same-skeleton weight-only control.
Artifacts: `experiments/out/salvage_skintokens_conditioned/`. GPU inference and
binding evaluation are in progress; no acceptance is claimed.

The [conditioned trial](../salvage-skintokens-conditioned.md) is complete. Exactly
one prediction received the supplied 85-token skeleton prefix; only unused Root
was trimmed, leaving 22 deforming joints. Returned joints match the decoded prefix
exactly, with source-to-tokenization drift up to 0.439% diagonal. Upstream transfer
fails on an armature-name lookup after inference; saved artifacts are retrieved
and transferred locally without another prediction. GPU final state is EXITED.

On the same returned skeleton, existing heat weights reach 873.90% run/384.46%
probe peak strain; learned dense weights reach 234.99%/106.06%, but several regional
and p95 measures regress. Standard top-four compression raises those learned peaks
to 812.43%/364.02%. This remains rejected for deformation. Both actual four-weight
GLBs pass roundtrip and source texture-pixel checks. Codex's sampled two-view review
and independent pose sheets are recorded in `completion.json`; engine/subframe and
continuous-playback review remain unperformed. No user acceptance or default
promotion. The source runner now retains saved prediction artifacts after export
failure and reuses recovered results without restarting the GPU. 156 tests pass.

## Saved conditioned binding: compression follow-up

The user authorized compression preservation and GPU startup work. One existing
pose-aware four-weight codec is tested on the saved conditioned dense weights;
there are no new model predictions or motion edits. Calibration's 133 generic
poses are separate from the frozen run and 21 challenge poses. Run maximum strain
falls from 812.43% to 445.49%; challenge maximum from 364.02% to 257.11%. Both remain
worse than dense (234.99%/106.06%); run p95, head-mask peak and small boot metrics
also regress. The candidate remains rejected, with no default promotion.

Actual GLB roundtrip passes at 0.00004664% diagonal. Codex reviewed six sampled run
frames in two cameras and nine two-sided independent pose samples; whole-body
visual changes are subtle and lower-body distortion remains. No engine, subframe
or continuous-playback acceptance. See the [report](../salvage-conditioned-compression.md)
and hash-bound `conditioned_fit4/completion.json` under the conditioned output
directory. Original user rejections are preserved.

The separate startup-only experiment exercised the guarded lazy Blender service
on the existing A100 pod. Agent ready: 37.84 seconds; Blender service ready:
201.31 seconds; full benchmark including retrieval/stop: 247.59 seconds. No model
prediction or checkpoint load occurred. Neither TokenRig nor Transformers loaded
in the Blender process. The first resume request failed generically; one bounded
retry succeeded. Pod final state EXITED. This is not an end-to-end comparison to
the prior 19-minute conditioned job. The adapter remains opt-in.
[Startup evidence and limits](../skintokens-startup.md). Full local
suite: 165 tests passed, including the subsequent upload retry coverage.

Subsequent live I/O tests: the source character loads and deserializes correctly;
the native export request reaches the same pre-existing `Deckhand_Humanoid`
object/data-name lookup exception. An initial proxy upload failure and a harness
payload-protocol mistake are preserved, and the corrected client records the
server exception. No failed attempt is counted as an export pass. Service times
of 27.17 and 52.19 seconds on later resumes also show cache/host variability, so
the 201.31-second measurement is not a guaranteed cold-cache speed. All pods are
stopped; no inference was repeated. Local fast-start opt-in remains disabled until
the export blocker is resolved.

## Armature export repair

The user authorized the next exporter fix. The saved source character, existing
prediction and action remain the active artifacts. The adapter now retains actual
Blender armature objects instead of looking up objects by data/asset names, sets
the correct active parent, and clears weights using the real mesh vertex count.
The three-vertex regression exposed a crash in upstream's hard-coded range(990);
a 1,002-vertex regression verifies that stale influences are cleared as well.

The original named-rig failure is reproduced locally; four repaired Blender
cases pass. One live no-inference smoke run passes both native and use_origin
export/reload. Source triangle/corner geometry, weights, joint names/hierarchy,
rest matrices and retained source texture pixels pass the recorded checks.
No animation, engine or nearest-neighbor transfer acceptance is added. The prior
deformation rejections remain controlling. Source/GLB/script hashes and exact
tolerances: [export repair report](../skintokens-export-repair.md) and
`experiments/out/skintokens_armature_fix/completion.json`.

Fast service enabled in local settings and shared by normal/conditioned runners;
library default still opt-in. Completed conditioned-run reuse is verified to avoid
GPU startup. Full suite: 169 tests, plus four Blender fixtures. Service readiness
46.19 seconds in this run, with uncontrolled cache conditions; 100.74 seconds for
the whole I/O smoke including stop. Zero new predictions; pod EXITED.
