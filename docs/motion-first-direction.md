# Salvage motion-first direction: recover motion, adapt proportions, then qualify skin

Decision approved by the user on 2026-09-13: “lets try that. log this as the direction.”
The objective remains AI video to believable animation on the Salvage character.

**Saved good path for human/humanoid AI-video work (2026-09-15):
[human-first video to game animation](human-first-game-animation.md).** After
reviewing the smoothed four-action Salvage collage, the user asked to save this
workflow as a good path. Prefer this exercised SAM-Body4D/human-review/character-
transfer route for continued human/humanoid AI-video work. The original rig is reused; source
review, measured smoothing and actual engine checks remain part of the process.
This endorses the route, not unresolved foot/prop contacts or production quality.
The [current operating workflow](locked-animation-workflow.md) routes animal
video separately. The dated trials below retain the earlier decision history.

**Earlier user-approved trial (2026-09-14): fresh human-first fall.** Generate a
normally proportioned adult doing a short step-and-fall, recover the human with
SAM-Body4D, and review that motion before any Salvage transfer. The user chose
this practical animation trial after asking to step back from calibration work.
The exact-intrinsics calibration ablation below is deferred, not discarded.
This changes source appearance, action realization and camera as well as anatomy;
do not claim a proportions-only causal test. [Trial record](reviews/human-first-fall.md).

The fresh human trial completed all 144 frames. Its sampled body action is
promising, but raw camera/root motion is held from Salvage transfer: focal changes
at 32-frame batch boundaries coincide with depth jumps. The next bounded check is
one recorded clip-wide camera estimate on this same source, preserving the raw
baseline and reviewing contacts and both views before character adaptation.
That [camera trial](reviews/human-fall-camera.md) now passes its bounded diagnostic:
the targeted jump is 94% smaller and the worst sequence jump is 87% smaller,
with essentially unchanged sampled silhouette agreement. Keep the explicit
clip-camera option; residual root/pose discontinuities and contacts still need
qualification. No Salvage transfer or general default promotion has occurred.

The [local support/root trial](reviews/human-fall-support.md) further reduces the
residual four-second position pop by 49% with every joint pose preserved. It also
exposes support contradictions that root-only smoothing cannot fix. Keep the
bounded filter experimental; the next recovery improvement must address
articulated pose and phase-specific contacts with camera/ground uncertainty.

The user then requested a [diagnostic transfer onto Salvage](reviews/salvage-sam-fall.md).
That preview is complete on the original conditioned SkinTokens rig, with the
human motion frozen, explicit landmark/proportion mapping and a separately
recorded target-floor correction. It retains the upright opening and recognizable
fall in inspected views. Palm contact, deformation and temporal quality still need
review; this does not turn upstream diagnostics into accepted production motion.

The user's next [forward-roll-and-stand test](reviews/salvage-sam-roll.md) stopped
at source review: two bounded image-to-video attempts produced head/handstand
motions and returned to crouching instead of rolling. No roll GPU run or target
transfer occurred. Obtain a source with the actual action before judging SAM's
inversion handling; preserve the improved fall as the user-reviewed baseline.

**Selected reconstruction experiment (2026-09-13): SAM-Body4D.** The user chose
this route after reviewing alternatives. Pause the GVHMR/SMPL-X setup path;
retain its evidence. Use the existing Soldier control and Salvage natural-fall
video, with full SAM-Body4D segmentation and occlusion recovery enabled for the
first bounded trial. [CUDA trial and body-motion review](reviews/sam-body4d.md).
The September 14 control and fall ran successfully, but the fall remains rejected
for target transfer. The source-reference camera explains part of the apparent
opening tilt; out-of-plane arms and landing orientation still fail. Keep raw
camera-space results and the explicitly assumed reference-world view separate.
No new unchanged-input run or skin repair is justified by technical completion.

**Known-pose calibration completed (2026-09-14):** three exact Salvage renders
produced all 48 frames, with roughly 99% mask overlap but 29–35% focal-length
underestimation and substantial torso/arm errors. Camera/world conversion passes;
a diagnostic global rotation cannot repair the forward reach. The next bounded
experiment is to supply exact camera intrinsics before body inference on these
same frozen controls. Do not apply another pose bias or retry the full fall yet.
[Calibration evidence and limits](reviews/sam-body4d-calibration.md).

The current approach has mixed uncertain motion reconstruction, character-specific
proportion adaptation, contact repair and deformation repair. Local posture and
contact improvements have repeatedly regressed the overall action. Stop extending
the rejected opening-reference blends and clip-specific posture patches.

## Development sequence

1. Recover a coherent humanoid motion representation: rotations, root travel,
   facing, timing and contacts, with uncertainty attached to unobserved quantities.
2. Judge the action on a simple human mannequin before fitting the target character.
   Compare with the original video at native timing and from two useful views.
3. Transfer that same frozen motion to the target proportions with one explicit
   mapping. Adapt contacts/reach/clearance separately, preserving the action.
4. Inspect skin deformation with motion frozen. SkinTokens remains a rigging stage;
   a good reference animation does not qualify a SkinTokens binding.
5. Retain per-phase source, contact and visual rejection checks. Numerical compliance
   with a chosen prior is not evidence of a believable performance.

Use a known 3D action through exactly the same transfer stage as a control. Require
visible improvement in the short step-to-fall segment before extending work to a
whole animation suite. Preserve the user's rejections and every baseline. No new
GPU job or skin repair should be justified solely by a lower aggregate error.

## First diagnostic and architectural limit

The installed MoCapAnything route is conditioned on the supplied character rig.
Rendering its cached output on a standard-proportion mannequin is a diagnostic
retarget, **not independent canonical-human inference**. Label that provenance.
The first trial compares the cached decoded and root/contact-recovered fall with
the saved Soldier Run, through one shared mannequin-to-Salvage transfer. Reuse the
current original conditioned SkinTokens rig; the earlier attractive direct run
used a different bind and cannot qualify this one.

The Soldier Run is a known running-motion control, not a known fall. The saved
procedural/curve falls are not trusted natural-fall ground truth. An independent
human motion-recovery route and a matched known-3D fall benchmark remain unproven.
If motion already fails on the mannequin, prioritize that recovery layer. If the
control fails after transfer, localize mapping, contacts and binding separately.
Do not infer that one failing layer excuses another.

[First diagnostic record](reviews/motion-first-diagnostic.md).

The [independent human-body preflight](reviews/independent-human-recovery.md)
ran fal SAM 3D Body on a human control and two Salvage fall poses. Silhouette
input bypassed failed character detection, but the opening retained severe
depth lean in orthogonal inspection. This was single-image inference; GVHMR's
hosted demo was unavailable and no temporal/world recovery ran. Keep independent
motion recovery as the direction, and require explicit camera/world-orientation
evidence before accepting source-side pose agreement or transferring to Salvage.

The [temporal recovery attempt and local setup](reviews/temporal-human-recovery.md)
preserve a failed hosted GVHMR control request and a prepared local MPS environment
with verified public checkpoints. Actual temporal inference remains untested:
the registered SMPL-X neutral body-model file is the remaining setup input.

### Forward-roll source recovered through better conditioning (2026-09-15)

After the user requested improved prompting, the roll trial now has a complete
AI-video roll and stand under `human-roll-kling-wide-source/`. A crouched gym-mat
reference and concise action prompt, followed by a Kling comparison and wider
framing revision, produced a source accepted for diagnostic recovery. Preserve
all failed candidates. This improves source preparation only; no new SAM or
Salvage result yet. See [source trials and exact limitations](reviews/salvage-sam-roll.md).

### Full roll recovery exposes root-depth instability (2026-09-15)

The reviewed wide roll now completed full SAM recovery (145/145 frames). The
recovered human retains inversion and the upright finish in sampled two-view
review, but depth-dominated root jumps remain despite clip-wide intrinsics. The
unchanged root filter requires 0.14515 units of correction versus the 0.03 limit
and is rejected; no Salvage roll transfer. GPU stopped after 15.8 minutes. Keep
articulated poses frozen for the next clip-level depth/support investigation.
See [full recovery evidence](reviews/salvage-sam-roll.md).

### Bounded root solve reaches diagnostic Salvage roll (2026-09-15)

A local whole-clip translation solve plus deterministic image-bound backoff reduces
the largest roll depth step by 83.6%, preserving all body poses. Four synthetic
controls pass; a saved fall improves less and does not meet the roll's aggressive
improvement target. This is a candidate stage after SAM recovery and before
character transfer, not a promoted default. The original SkinTokens-rig Salvage
preview retains the roll and upright finish, but its large inversion floor lift
and imperfect hand contact expose remaining scene/target support work. Keep
position stability, contact plausibility and skin quality as separate decisions.
No new GPU or SkinTokens inference. See [results and limitations](reviews/salvage-sam-root-trajectory.md).

### Two-jump first-output test (2026-09-15)

The user selected a saved two-jump source after the one-jump source contract
failed. One full SAM run and phase-aware position processing produced both
jumps/turns on the original Salvage rig without joint or ending cleanup.
Airborne support terms were disabled using reviewed source intervals. The
position fit preserves jump heights but still fails the depth-stability bound
after image-feasible backoff; retain this as partial generalization, not a new
default success. Native half-frame testing also finds a small landing penetration.
See [the first-result review](reviews/salvage-sam-jump-turn.md).
