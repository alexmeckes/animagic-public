# Spider: agent finishing on the saved SkinTokens rig

Completed one eight-pose correction pass and one targeted follow-up. The selected
result is `experiments/out/spider_walk_v2/video-guided/agent-finish/refined/`.
The original source, geometry/materials, calibrated 43-bone SkinTokens rig,
weights, root translation and body rotations are preserved. The feet follow the
reviewed source poses more closely, and measured surface stretching and native
foot-path curvature decrease. Physical foot planting and seamless looping remain
unqualified; user acceptance is unset.

This exercises the [agent-assisted finishing policy](../agent-assisted-finishing.md).
It does not improve the automatic tracker or validate fully automatic recovery.
No new video generation, tracking, ActionMesh, SkinTokens, TypeSafe or remote GPU
inference ran. Fitting used local CPU; delivery used Blender and Godot.

## Correction work

The frozen baseline is `video-guided/result/`, with its fitted motion retained in
`video-guided/full-temporal/`. The first finishing pass is separately preserved in
`video-guided/agent-finish/`; the selected follow-up is its `refined/` subfolder.

Eight correction frames at 6 fps: 4, 6, 10, 16, 18, 23, 26 and 28. Sixty visible
foot-tip observations were supplied, with obscured tips left unknown. Four frames
reuse the previous tracker audit and four were newly marked. The reused audit
frames are now fitting inputs and no longer held-out evidence for this animation.
Existing reviewed anchor poses and the original projected opening remain inputs.

Visible 2D tips are observations. PCHIP paths between them, baseline-relative foot
depth, local rotation limits and temporal regularization are authored priors.
The solver adjusts only the existing leg-chain rotations, with fixed lengths and
unchanged skin. First-pass leg rotation edits reach 40.26 degrees; they are pose
corrections, not merely resampling. Their effects blend across the five-second
clip, while the opening and body motion stay fixed.

The first pass used 350 L-BFGS iterations (1.89 seconds of local fitting). A check
at two additional source times exposed premature extension in the negative-X front
and rear legs at frame22. The single follow-up adds those two visible tips and
allows only those chains at frames21/22 to move. It took 0.90 seconds; all other
local rotations and every root translation equal the first pass exactly.
Total: nine additional correction poses, 62 tip observations, two fitting passes.
The correction log records scope, observations, authored choices and elapsed work.
These timings exclude annotation, rendering and review, which take longer.

## Evidence

The original eight-pose correction set's projection p95 falls from 70.60 to
0.19 pixels. This is fit-data agreement, not independent validation. At frame22,
the follow-up reduces the two tip errors from 48.06/59.33 to 0.20/0.65 pixels.
Frame22 consequently stops being a held-out check. Frame12 remains unsupplied as
a correction pose: its eight-tip median is 5.86 pixels and p95 31.30 pixels,
against approximate manual tip labels with about 20-pixel uncertainty.
Single-view depth and foot contact remain ambiguous.

The final exported-curve surface edge-ratio p99 is 1.043 versus baseline 1.049;
maximum edge ratio falls from 1.394 to 1.283. Duplicate-position seam separation
is zero. Minimum surface Z improves from -0.020 to -0.016 under the uncalibrated
rest-floor convention, so clearance/contact is still not approved. Native foot
second-difference p95 falls from 0.108 to 0.081 and maximum from 0.249 to 0.143;
this is a motion-path diagnostic, not proof of planted feet or smooth perception.

The follow-up's initial metric report mistakenly evaluated reduction on the
unchanged first-pass correction set. Its original report is retained. The current
metric report uses the declared frame22 targets, recomputed from saved projections
without rerunning optimization. Executed solver snapshots retain each actual run.

## Actual delivery and review

- `spider-walk.glb`: one five-second animation, 43 bones, one skin, zero morphs.
- `spider-walk.blend`: editable skeletal animation.
- `spider-finish-before-after.mp4` / `.gif`: AI video, frozen baseline and finished
  actual GLB in three synchronized columns. Before/after share the exact camera.
- `spider-walk-comparison.mp4` / `.gif`: AI video beside actual finished GLB with
  its driving skeleton overlaid. `spider-walk-preview.mp4` is unobscured playback.
- Blender actual-GLB reimport: 601 samples at 120 fps, maximum discrepancy 9.24e-6.
- Godot imported skeleton/skin: 601 samples at 120 fps, max discrepancy 3.65e-5.
  Both pass the existing 1e-4 tolerance, including between exported 60-fps keys.
- Visual inspection: all 31 native poses in two opposing views, six additional
  subframes around the targeted fold, six Godot rendered poses, and selected
  source/before/after comparisons. Ordered image inspection and numerical checks
  were performed; continuous normal-speed playback was not independently watched.
  Normal-speed videos are delivered for review. No gross mesh tear was observed;
  remaining depth/contact limitations stay explicit.

This is a five-second traveling clip with an unmatched endpoint, not a seamless
walk loop. GIF repetition includes a reset. No final gait or production acceptance
is inferred from fitting accuracy, export parity or the workflow decision.

`workflow-review.json` and `refined/delivery/visual-review.json` bind the evidence
to hashes. Both earlier animation candidates and the failed CoTracker trial remain
unchanged. No shared solver defaults or existing human-suite outputs were changed.
