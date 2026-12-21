# Harder-action test: forward roll, crouch, stand

**Current outcome:** Full SAM recovery and a local bounded clip-level position
solve now produced a diagnostic roll on the original Salvage rig. Maximum human
depth step is reduced 83.6% with every body pose unchanged. The original short
filter and unbounded fit remain rejected. Target hand contact and a large inversion
floor lift remain unresolved; this is not production acceptance. No additional GPU
run. See [the position trial and target review](salvage-sam-root-trajectory.md).
Source-generation and earlier recovery failures below remain historical evidence.

September 15, 2026. The user approved a harder animation after positively reviewing
the [Salvage fall](salvage-sam-fall.md). Preserve that fall and its exact preview as
the comparison baseline; the new action tests inversion, hidden limbs, changing
support and recovery to standing.

The intended path remains realistic human AI video → full SAM-Body4D with one
clip-wide camera estimate → five-frame quadratic root-only filter → the same
geometric Salvage mapping → separate mesh-based floor correction. The original
Salvage rig, skin weights and materials stay fixed. No new rigging, procedural
replacement or action-specific pose patch is included.

One eight-second reference is requested from the same initial actor frame using
the same fal image-to-video endpoint. The actor should pause, roll forward with
hips/feet passing over the shoulders, recover into a crouch, stand and hold. The
generated clip must be inspected before GPU recovery. A request is not evidence
that a coherent roll or stationary camera was produced.

The bounded budget is one source and one full GPU recovery when the source is
usable, with the existing 30-minute GPU session cap. Record source quality,
technical inference completion, inverted-body quality, root-filter bounds and
target appearance separately. If a stage fails, preserve the failure instead of
tuning this action until it looks like a general workflow success.

Case folders are `experiments/out/sam_body4d/human-roll/`,
`experiments/out/sam_body4d/human-roll-root/` and
`experiments/out/salvage_sam_roll/`. Existing fall artifacts are not overwritten.
The transfer/render/package scripts now accept a roll case and actual frame
count; their mathematical mapping, camera policy and correction settings remain
the same. A known-run control through the same transfer remains available.

The first eight-second source was rejected before GPU recovery. Its sampled
frames show a sustained headstand followed by returning the feet to a crouch,
without a complete forward roll over the back. Its receipt, source and review
are preserved in `human-roll-source-rejected/`.

One evidence-based source revision uses a shorter, six-second request with a
concise continuous-roll instruction and explicit no-inverted-pause constraint.
The generation budget is amended to this single revision; if it still fails,
stop before GPU recovery rather than sweeping more prompts. The existing known-run
control through the parameterized transfer is verified to reproduce its saved
rotations and positions exactly.

## Outcome: source action rejected; downstream stages not run

The revised six-second source also fails. The sparse whole-sequence sheet and
every frame from 25 through 64 show a crouch, handstand-like bent-leg kick, return
to crouch and stand. There is no complete forward rotation or rolling contact
across the back. The failure is not a fast roll missed between sparse samples.

Both sources are retained with request receipts and source hashes. The revised
source hash is `8e6a73391d71d4bd944f41d5ca053f9db1505eda1af9debd856fdb4ccca616e1`;
the first is `50867fc63857095c8c8a9f51c5cf8511d6a9e6138b87768617abc965eb5247d1`.
The revised case's `workflow-review.json` binds the media, dense review and source
rejection. `proceed_to_diagnostic_recovery` is false, so the execution wrapper
cannot start the GPU on this candidate.

No GPU recovery, root filtering, Salvage transfer, new SkinTokens or animation
export ran for the roll. Therefore this is evidence of failed action generation
with this image/prompt/model setup, not a failed SAM roll reconstruction or proof
that the overall workflow cannot handle inversion. The promising fall remains
unchanged, with the user's positive feedback recorded separately from technical
contact or engine acceptance.

Next: obtain a source that contains the intended roll through a different source
conditioning strategy or reference. Do not continue prompt sweeps on these same
inputs or send a mislabeled handstand through the downstream pipeline. The
parameterized roll/variable-frame-count code is prepared and syntax checked;
its roll inference and rendering branches remain untested on a valid roll.

## User-authorized positive floor-contact prompt test

The user requested improved prompting after reviewing the failed source. This
reopens source generation for one changed hypothesis: replace repeated negative
headstand/handstand language and feet-over-head emphasis with a positive, low
tucked roll and an explicit shoulders → mid-back → lower back → buttocks support
sequence. The mid-roll back-on-floor pose is the missing observable discriminator.
Keep the same actor image, endpoint and six-second duration. Save the new case
under `human-roll-grounded-source/`; both rejected sources stay immutable.
This is a hypothesis about prompting, not evidence that negation caused failure.
Inspect source action and natural motion before any GPU recovery.

The positive text-only candidate also repeats an inverted balance and reversal
(source SHA `0ff6ea30d707be2469026e409a78b239c3acac30ff5842d55ebb7faf5eb8ab0a`).
It is rejected before GPU. A further changed hypothesis uses a built-in-imagegen
starting frame: same actor appearance, low crouch on a gym mat, side profile and
open forward space. A concise gymnastics demonstration prompt replaces the long
body-part sequence. This bundles image and prompt changes. One such candidate
is saved separately under `human-roll-mat-source/`.

The mat/crouch Gemini candidate initiates inversion but omits the exit rotation:
frame 28 jumps directly to an upright squat at frame 29. Dense review frames
14–37 rejects it for temporal discontinuity (SHA
`3d9a144e16fc578dc6862412f21a27a9fd1189a24e011608e3150bdca1189f7e`).
One model-comparison candidate uses Kling 3 Pro, the same crouched reference,
identical action prompt and six seconds. Native audio is disabled; remaining
Kling settings are defaults. Save under `human-roll-kling-source/`. This tests
continuous action generation, without changing SAM or attempting pose repair.

Kling produces a full shoulder/back/seated forward-roll sequence with the same
mat image and prompt (source SHA
`1f7cc383fb17d53b79588d9453be2a1e5a5dd8d3839364feb95d1dac0f744aa4`).
However the standing head is cropped near the end; full-action sampling does
not qualify the source for recovery. One targeted framing revision pulls back
the starting image using built-in imagegen, reducing the crouched actor to
about 28% of image height. Same Kling endpoint, exact prompt and six-second
duration; output `human-roll-kling-wide-source/`. Recheck action, continuity
and framing because regeneration can change the actual motion too.

## Current source: complete roll, ready for diagnostic recovery

The wider Kling source has a continuous forward roll and stand with full-body
framing, SHA `972959f458f6f433d0217878289028242734e25bb663be10b587f843f5c60dac`.
It contains 145 frames at native 24 FPS (6.04 seconds), 1916×1080 pixels. Review
covered 24 full-frame samples and every action/recovery frame 28–123 using three
detail sheets. The detail-sheet crop clips some late head/hand pixels; the
original video and full-frame sheet retain the entire actor. No retiming,
interpolation, hidden cuts or source pose repair was applied locally.

The actor prepares briefly on his knees, rolls across shoulders/back, exits
through sitting and a squat, then stands at about 4.7 seconds with an ending hold.
The motion is deliberate, rather than a fast textbook roll. It is accepted by
the agent only for diagnostic recovery; this was time-indexed frame review, not
a continuous normal-speed playback assessment. Far-side limbs, finger anatomy,
exact physical contacts and camera calibration remain unverified. No user
acceptance is inferred. The source and review are hash-bound in
`human-roll-kling-wide-source/workflow-review.json`; first-frame subject box and
native media metadata are staged in `input.json`. No SAM GPU, SkinTokens,
root filtering, Salvage roll transfer or new animation export ran in this turn.

Practical findings: a motion-ready start, matching gymnastics setting and simpler
action prompt helped source development. The same mat image/prompt still failed
on Gemini but produced the complete roll on Kling; this is one comparison, not
a provider ranking or proof of an individual prompt phrase's effect. Plan
framing for the tallest/fullest pose, not just the crouched first frame. Inspect
the transitions densely: a sparse sheet initially concealed Gemini's missing
rotation. Preserve source provenance and failures rather than adding constraints
to downstream reconstruction to compensate. The improved Salvage fall remains
the target baseline. Next: stage this exact accepted candidate for one bounded
clip-camera SAM recovery and inspect the recovered human before transfer.

## Full SAM trial on the reviewed wide source

User authorized the recovery trial. The old rejected canonical `human-roll/`
source is preserved by moving its entire directory to
`human-roll-source-rejected-02/`. The reviewed wide Kling source is copied byte
for byte into `human-roll/` with its subject box and hash-bound source review;
source frames link to the immutable original. One full SAM run uses the existing
clip-camera policy, seed 23 and a 30-minute A100 session cap. No source
regeneration or new SkinTokens. Review the recovered human before target transfer.

## Full recovery outcome: motion retained, root filter rejected

SAM-Body4D revision `21af1020979ef32ddf6be3597ef59a68bad2f1bf` completed
145/145 frames at 24 FPS with finite outputs, constant shape/scale parameters
and the same estimated focal length (1995.5804 px) across all batches. Five
amodal-segmentation calls completed; RGB completion was enabled but invoked zero
times. This used full SAM3/body/occlusion processing, not new SkinTokens.

Codex reviewed source/mask/projected-joint samples and raw native MHR renders from
the camera side and orthogonal view at frames 0, 32, 36, 43, 48, 52, 55, 60, 72,
84, 120 and 144. The crouch, inversion, back-to-seat recovery and standing finish
remain recognizable. Ending torso tilt from camera-up is 2.27 degrees median.
These are sampled-image observations, not continuous playback, calibrated
gravity/contact evidence or proof of the hidden limb depths. Native-time
`human-roll/output/comparison.mp4` is the diagnostic deliverable; it is verified
as 145 frames at 24 FPS. The inspection Blender file is a static inspection
scene, not a baked character animation.

The largest camera-translation step is 0.26087 native model units at frame 36;
its vector is [0.02142, 0.01317, 0.25966], dominated by camera depth. This is not
a focal-length batch jump: focal length never changes. The fixed five-frame
quadratic root-only smoother reduces the maximum step to 0.14951 but changes
translation by up to 0.14515 units at frame 35, above the frozen 0.03-unit limit.
Projected shifts pass their limits (p95 2.31 px, max 5.15 px), demonstrating that
small image shifts can still conceal substantial depth corrections. Every
non-camera/non-projection native array is verified bit-identical after filtering.

The filter is rejected and retained under `human-roll-root/`; its hash-bound
review explicitly blocks Salvage transfer. No target roll, mesh repair, pose
patch, new SkinTokens or accepted animation export was produced. The existing
known-run transfer still matches saved rotations and positions exactly; the
improved fall preview hash remains unchanged.

Total GPU session: 946.24 seconds (15.8 minutes), stopped with status EXITED.
Recorded portions: runtime bootstrap 88.57 s, smoke check 23.04 s, model
initialization 251.95 s, inference job 763.85 s including initialization, packing
19.55 s. Parts overlap/nest and should not be summed blindly. This source is
1916×1080, larger than the earlier fall; timing alone does not isolate a cause.

Next substantive test: recover a clip-level depth/root trajectory while freezing
these articulated poses, using explicit, action-appropriate support evidence and
source projection constraints. Keep camera-depth uncertainty visible and compare
against the raw roll plus the saved fall; do not simply increase smoothing or
relax rejection bounds. The source action problem is substantially improved;
world placement and temporal depth are the current barrier to target transfer.
