# Salvage walk: arms on corrected torso and shoulder binding tests

**Retain the arm-motion candidate for review. Reject all three shoulder-weight
candidates.** Source hand alignment improves with lower, more relaxed arms and the
previous torso/feet intact. Shoulder pinching is not solved: local weight changes
trade compression for stretch, including on excluded challenge poses.

## Intent and provenance

Same Salvage deckhand and five-second in-place AI walk. Video reconstruction path;
existing SkinTokens rig, crotch patch and saved GPU recovery. Only local CPU fits
and Blender diagnostic rendering ran. No new GPU, SkinTokens, fal or video call.
Z-up rig space, X lateral, −Y forward. Same64keys at12.8FPS, selected source
indices floor(t×120/64) from the120frame24FPS clip. No loop/ending change.

Immutable baseline: `experiments/out/salvage_walk_posture_fit/candidate.npz`.
Retained review candidate: `experiments/out/salvage_walk_reattach_arms/candidate.npz`.
Use it with the unchanged `salvage_walk_crotch_fit/rigged.glb` / `rig_data.npz`.
No new accepted rig or animated export was produced. Each trial's `protocol.json`
freezes inputs and budget. Per-directory `review-hashes.json` binds motion,
weights, scripts, metrics and media to this review. Reviewer: Codex agent,
2026-09-13. No user acceptance inferred.

## Arm hypothesis and evidence

Moving the shoulders invalidated the old arm placement. One500-step float64 CPU
Adam fit with17cubic temporal spline coefficients per degree of freedom re-fits
sagittal swing, lateral abduction and elbow flex. Head,torso,pelvis,legs,feet and
shoulder anchors are fixed. Only six arm global rotations and four downstream
joint positions change. Head and boot surfaces remain exactly unchanged.

Observed: existing blue hand-component centers in native source pixels. Near has
48fit/16excluded observations; far has11fit/4excluded partial observations.
Frame%4==2 coordinates stay out of the loss. These are reused same-video checks,
not independent3Dtruth. Inferred: relaxed gravity-down arms, bounded bends, hand
following forearm, soft opposing swing in hidden intervals. Camera and side
identity remain assumed. Exact far-arm depth and palm twist remain unknown.

Clearance uses per-frame convex hulls of the actual posed Hip/Waist/Spine01/
Spine02 mesh vertices, replacing the older lateral slab. A.003rig-unit outside
margin is a prior. This is a conservative geometric envelope, not an exact
triangle-intersection or physical collision test. Audit recomputes the envelope
from each candidate's actual mesh and checks all selected distal vertices.

| Arm measurement | Posture baseline | New arm fit |
| --- | ---: | ---: |
| Near excluded source error mean |32.58px|7.02px|
| Near excluded source error maximum |56.44px|27.15px|
| Far excluded source error mean |62.62px|41.89px|
| Far excluded source error maximum |71.70px|48.12px|
| Distal samples inside convex torso envelope, keys |0|0|
| Arm edge stretch maximum |2.141×|2.209×|
| Arm edge stretch p99 |1.400×|1.459×|
| Minimum arm edge ratio |.05097×|.02626×|

Far swing now spans−40.35°..17.77°; near spans−20.39°..36.02°. Their missing/depth
phases still depend on priors. Better pixels do not establish a correct full gait.
Motion makes existing shoulder compression worse; this triggered separate skin
trials rather than adding a skin-strain loss to suppress the needed arm movement.

## Frozen-motion shoulder tests

All three tests use the exact new arm-motion bytes and retain the crotch patch.
21saved challenge poses are excluded from fitting and measured per pose. They
remain reused development regressions. No motion is refitted to improve skin.

1. `salvage_walk_shoulder_bind`: one deterministic cleanup on727vertices, removing
   pelvis/leg weights and normalizing existing upper supports. Region: dominant
   L/Rclavicle or upperarm,restZ.43..67,nonzero lower-body influence. Worst shoulder
   compression improves .0263→.0420, but region stretch grows2.209→3.324 andp99
   1.685→2.144. Rejected.
2. `salvage_walk_shoulder_fit`: one650step coupled posed-edge fit on1392shoulder/
   upperarm-dominant vertices in the same height band. Four imposed anatomical
   supports per side; six walking frames plus37neutral/single-joint calibrations.
   Walk stretch grows2.209→3.512; excluded-probe region stretch4.132→9.494.
   Rejected. Diagnosis: edge5465–5468 crosses into the neck. Vertex5468 legitimately
   had Neck/Head weights, erased by the imposed arm-only support set. Its adjacent
   vertex5465 retains those supports. Dominant bone is not a semantic region label.
3. `salvage_walk_shoulder_supports`: new650step hypothesis preserves all original
   non-leg supports, including Neck/Head, and fills only spare slots with nearby
   arm/trunk supports. Same1392vertices, training poses, fixed boundary and frozen
   motion. Probe maximum improves versus trial2 but remains worse than original:
   4.132→4.910. Walking maximum2.209→3.023 andp991.605→1.731; all64walking-frame
   regional maxima regress. Compression improves .0263→.0938. Rejected.

Trial1 uses a narrower region; compare each trial with its own frozen region and
baseline, not directly across the different p99 cohorts. Full per-pose reports
and unchanged-vertex errors are saved. None is promoted or used in the preview.
No rejected skin candidate was exported or rendered; numeric regressions were
sufficient to reject before that work. Candidate3 was additionally audited at
subframes as diagnostic evidence; it is not the delivered skin.

## Validation and visual review

All protected skeleton transforms match exactly at keys; bone-length error is
below1e−10. Local quaternion SLERP plus linear root and FK was checked at253times.
Boot and head surface errors against the prior posture version are exactlyzero.
Near/far boot minimum heights remain−.0002627/−.0002727rig units. Distal hands stay
outside the conservative body envelope at all253samples. This preserves prior
contact behavior, not a new no-slip/physical-contact qualification.

Actual unchanged patched GLB was imported in Blender;64keys rendered in the source
and alternate cameras. Pose heads match NPZ within1e−5. Prior baseline frames were
copied byte-identically. Source/before/after phase sheets and a16-frame alternate
close-up sheet were inspected: arms hang lower and swing around the steadier torso,
while the far arm remains uncertain and shoulder compression remains visible.
Visual review is sampled frames, not an observed continuous-playback session.
Four normal/half-speed MP4s were fully decoded:64frames each at12.8/6.4FPS.
Packaging initially started before rendering had copied the baseline frames and
failed on a missing PNG; it succeeded after render completion. No solver rerun.

## Decisions and workflow learning

| Stage | Decision | Evidence/limit |
| --- | --- | --- |
| Intent and rig | needs_review | Same target; existing rig challenges and shoulder defects retained |
| Source/visibility | needs_review | Better observed hand fit; sparse far coverage |
| Whole-body motion | needs_review | Retained arm candidate; posture fixed and source agreement improved |
| Contacts and timing | accepted for preservation only | Exact protected foot/head surfaces across253samples |
| Deformation | rejected for delivery | Existing shoulder pinch remains; three skin trials rejected |
| Loop/ending | not_checked | No seam changes or qualification |
| Animated export/engine | not_checked | Review NPZ/videos only; no accepted new rig |

Technical status: scoped checks pass. Overall status: needs_review; exportfalse.
The prior tilt feedback and all previous limitations remain in the decision
history. No shared solver defaults are changed and no generalization is claimed.

Next repair should use connected surface anatomy and neighboring support
transitions across shoulder,neck and torso; allow a broader boundary when needed
rather than cutting by dominant weight. Audit distant influences before accepting
a binding, but do not blindly strip every support that is unexpected in a coarse
region. Prove shoulder behavior on excluded poses before another skin promotion.
