# Fresh low-poly spider walk

Completed as a diagnostic skeletal prototype. The user selected a new spider walking test after rejecting the dog
turning-hop adapter. Motion path: novel-motion AI video reconstruction. Intended
deliverable: original textured spider mesh driven by a SkinTokens skeleton, with
walking animation, editable Blender file and skeletal GLB. A dense cache alone
does not fulfill this target. No rejected dog adapter is reused.

Start with one Hunyuan3D-v3 LowPoly generation, then one five-second Kling3 Pro
video from the original mesh at an elevated three-quarter angle. Prompt exactly
eight distinct legs, steady readable in-place walking, unchanged heading and a
fixed camera. Inspect the actual model and all source frames before recovery.
Generate one unconditioned SkinTokens skeleton/skin in the cached runtime, retain
its prediction and original surface transfer. Check eight-limb coverage before
motion fitting. SkinTokens and ActionMesh are separate GPU stages.

Use the standard frozen ActionMesh model for recovery. Keep source, raw motion,
any dense transfer and skeletal fit separate. Reject severe raw shape or action
failure before fitting. Retain original materials, inspect all eight feet and
opposing views, verify exported skin/joint tracks and zero morphs, and review
native and intervening playback. Loop, physical contacts and engine acceptance
remain separate; repeated preview playback alone is not proof of a clean loop.

Artifacts: `experiments/out/spider_walk/`; original generated asset:
`assets/gen/spider_walk/spider.glb`. The initial budget is one model, one video,
one ActionMesh inference and one SkinTokens prediction. Technical retries must
reuse saved request IDs or predictions; any quality retry requires a diagnosed
cause and an explicit bounded change, not a parameter sweep.

## Model, source and early rig result

Hunyuan returned a textured 3,102-triangle spider with eight distinct legs.
Original GLB is retained; normalization changes only coordinates. A high
front-oblique source camera exposes all eight distal tips. Kling returned 121
native frames at 24 fps (0–5s). The reviewed 31 frames at 6 fps preserve identity,
heading, leg tips and foreground gaps. Front/middle steps are clearer than rear
steps; biomechanics, depth and contacts are not established by this source.

One SkinTokens prediction produced 43 bones with eight distinct leg chains and
zero unweighted vertices. Original-surface parity is within 2.5e-7 normalized
units. Static weights revealed contralimb leakage: up to ~20% of an opposite front
foot was influenced by the tested distal chain. Preserve the raw rig.

A separate bounded calibration removes other-leg weights only in geodesically
certain distal leg cores: nearest-foot geodesic distance below 85% of foot-to-hip
reach, runner-up margin 0.05 of normalized span, total leg mass > .8 and own-leg
mass > .5. Keep the skeleton and existing within-leg weights; add no influences.
1,105 vertices changed. Sixteen isolated knee probes eliminate measured unrelated
foot motion (raw maximum ~.0224 of span, corrected 0); duplicate-position seam gap
is 0. Another 16 vertical-bend probes test a different rotation axis. Agent reviewed
all 32 analytic skin poses from opposing views: no visible tears or unrelated-leg
motion, with mild normal joint flexion. These are small isolated probes, not full
walking, contact or large-angle qualification.

## Completed prototype and delivery

Completed one model, one source video, one SkinTokens prediction and one standard
ActionMesh inference. GPU stopped after each job. The original 3,102-triangle
textured surface is now animated by the calibrated 43-bone SkinTokens hierarchy.
No skeleton replacement, morph targets or dense residual are in the exported GLB.

Raw recovery is **not qualified**: local lower-leg spikes appear from roughly
1.8 seconds, reaching 10.85 times rest edge length. A single opening-only similarity
registration and eight-leg, geometry-derived correspondence transfer preserve the
original surface. This diagnostic bounds local shape deformation; it does not
prove the recovered depth, foot plants or gait correct. The source registration
uses inferred geometric landmarks, not observed calibrated 3D landmarks.

The six-pose skeletal feasibility test passed before the full fit. The full clip
has 1.80% body-height surface error at the 95th percentile relative to the frozen
dense target. This measures transfer agreement, not accuracy against ground truth.
The final bone-driven surface has edge-ratio percentiles 0.951/1.051, maximum
1.313, and zero measured separation at duplicate-position vertices. Opposing-view
review of all 31 native poses shows the original body and eight legs intact.

Delivery files in `experiments/out/spider_walk/`:

- `spider-walk.glb`: actual skin, 43 joints, one five-second animation, zero morphs.
- `spider-walk.blend`: editable original mesh and bone animation.
- `spider-walk-comparison.mp4` and `.gif`: AI source at left, actual reimported GLB
  at right, with its driving skeleton projected over the surface.
- `spider-walk-preview.mp4`: unobscured actual GLB playback.
- `delivery/roundtrip.json`: all 301 samples at 60 fps match Blender's exported
  reference within 5.21e-7 normalized units.
- `godot_check/parity.json`: Godot 4.7 imported skin and transforms match the same
  samples within 2.81e-5. This is headless CPU skin evaluation.
- `godot_check/render/`: separate actual OpenGL engine renders at six challenge
  times, inspected with original materials and complete body visible.

The Blender review initially imported at the default scene rate before changing
it to 60 fps, causing a false timing discrepancy. Setting scene FPS before import
resolved the review mismatch without changing the exported motion. Godot provided
an independent timing/skin check.

**Status: diagnostic prototype, not a finished walk cycle.** Some leg lifts are
exaggerated and asymmetric; foot planting is unqualified. The rest floor is a
coordinate convention, not a calibrated video floor: minimum animated surface Z
is -0.061, and individual foot-height excursions reach 0.304 of body span.
The endpoint surface gap reaches 0.199 of span, so this five-second clip must not
be described as a seamless loop. GIF repetition is presentation only.

Current hash-bound agent reviews are `delivery/visual-review.json` and
`workflow-review.json`. User acceptance is unset. These geometric eight-leg
heuristics and binding thresholds remain case-specific; no shared defaults have
been promoted. The next quality work should target recovered foot depth and
step/contact consistency, with source-relative evidence, before any loop fitting.

## User rejection and source replacement

The user rejected the walking AI source after seeing the delivered comparison.
Preserve the previous prototype as a rejected-source diagnostic; technical export
checks do not supersede that rejection. See `user-source-rejection.json`.

The replacement source trial is `experiments/out/spider_walk_v2/`: same original
spider, unchanged saved rig, one new five-second Kling generation. Its bounded
hypothesis is short forward steps over a visible stationary floor, with travel
space in the reference, instead of an in-place prompt that produced leg waving.
Review the entire source before any new ActionMesh/GPU or skeletal transfer.

The replacement was generated and reviewed across 30 sampled frames. It retains
the character, repeated step-like movement and visible forward travel (the abdomen
advances about 14.8% of frame height). Convincing planted support remains uncertain,
and some swings remain oversized.
`spider_walk_v2/source-review.json` holds this candidate before recovery. No new
ActionMesh or SkinTokens GPU run occurred. A motion-reference-conditioned source
is the next hypothesis; this trial does not qualify text prompting alone.

## V2 recovery trial authorized

The user accepted the replacement source as sufficient to try recovery: “thats
good enough to try it”. This authorizes one standard ActionMesh recovery and
transfer to the unchanged, previously calibrated 43-bone SkinTokens rig. It does
not accept the final motion or waive foot/contact checks. The original source
rejection remains attached to v1. See `spider_walk_v2/trial-protocol.json`.

The v2 frames retain native times 0–5 seconds at 6 fps (31 frames). Cached BRIA
masking is followed by largest-component support cleanup, removing at most
0.264% of alpha mass to eliminate faint floor-grid leakage. Original video pixels
and the original masks are retained. ActionMesh uses a shared clip-wide crop;
preprocessing does not deliberately remove per-frame travel. This is still
uncalibrated single-view recovery. No new SkinTokens prediction is requested.

## V2 recovery and skeletal result

Completed one standard ActionMesh inference and retrieved the hash-verified
manifest. The A100 pod stopped after a 580.6-second session. No new video/model,
SkinTokens prediction, weights calibration or TypeSafe API request occurred.
The stored rig/material files match the previous calibrated rig byte for byte.

The raw body and eight legs remain recognizable, but some local edges stretch
24.3 times rest length and the later motion acquires excessive tilt and leg lift.
The original-mesh transfer is therefore a diagnostic, not approval of recovery.
Opening-only registration and fixed eight-sector local rigid patches are retained;
the rigid-motion control passes. No per-frame registration or invented travel
trajectory is added. A shared input crop preserves screen movement, but it does
not force the model to infer that movement as correct horizontal 3D travel.

Six action-specific probes (frames 0, 8, 13, 20, 25 and 30) passed fit feasibility.
The full 31-frame fit has 2.586% body-height surface error at the 95th percentile
against the dense target, and all declared foot-center/opening gates pass.
These measure transfer agreement only. Original bone lengths stay constant to
floating-point precision. The final surface edge-ratio percentiles are
0.919/1.071, maximum 1.498; duplicate-position seams have zero measured separation.

Actual deliverables under `experiments/out/spider_walk_v2/`:

- `spider-walk.glb` and `spider-walk.blend`: original materials, 43 SkinTokens
  bones, one five-second animation, no morph targets or dense residual.
- `spider-walk-comparison.mp4` / `.gif`: synchronized AI source and the actual
  exported skeletal mesh, with its real driving hierarchy as an x-ray overlay.
- `spider-walk-preview.mp4`: unobscured actual GLB playback.
- `delivery/transfer-check-front.jpg` / `-back.jpg`: six unobscured matched-camera
  dense-target versus actual-GLB comparisons.
- `delivery/roundtrip.json`: 601 samples at 120 fps, including between 60-fps GLB
  keys, maximum Blender reimport error 2.17e-6 normalized units.
- `godot_check/parity.json`: independently imported Godot 4.7 joints and skin,
  same 601 samples, maximum error 2.75e-5. Six separate actual OpenGL renders
  were also inspected; headless evaluation and rendering remain distinct checks.

**Outcome: completed diagnostic trial, not a qualified walk.** Late leg lifts,
body pitch, and foot depth remain visibly wrong relative to the source. Foot
height excursions reach 0.52 of original span, minimum surface Z reaches -0.155
against the uncalibrated rest-floor convention, and root motion has substantial
downward drift. Seamless looping is not qualified or claimed. The main failure
is already present before skeletal fitting/export; a better video alone has not
resolved 3D recovery. Final result acceptance by the user is unset.

The case scripts now accept `ANIMAGIC_SPIDER_CASE` so separate source trials do
not overwrite the v1 baseline. The GPU worker/dispatcher additionally accept
`ANIMAGIC_SPIDER_REMOTE_CASE`; v2 used `/tmp/animagic_spider_walk_v2`. All defaults
still target v1. Numerical checks and visual reviews are recorded separately in
`workflow-review.json`; none of these case-specific heuristics is promoted.

The subsequent [assisted video-guided fit](spider-video-guided.md) preserves this
baseline and the calibrated rig. It reduces tilt and excessive foot lift without
a GPU rerun, but missing foot observations still prevent gait acceptance.
