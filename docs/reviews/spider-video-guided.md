# Spider: assisted video-to-SkinTokens fitting

The saved v2 video now drives the unchanged original mesh and calibrated 43-bone
SkinTokens rig directly. This improves body stability and leg height compared with
the ActionMesh/dense-transfer baseline, but does not qualify the gait, physical
contacts, seamless loop, or a fully automatic workflow. User acceptance is unset.

## Fixed inputs and bounded hypothesis

All artifacts are under `experiments/out/spider_walk_v2/video-guided/`.
The v2 source, original geometry/materials, calibrated rig, weights, and bone
lengths remain unchanged. No new generation, GPU run, SkinTokens invocation,
ActionMesh decoder modification, or weight repair was performed. This is a
replacement motion solve against video observations, not a repair of ActionMesh.

The hypothesis was that source-space landmarks and an existing skeletal model
could avoid the incorrect depth and tilt already present in raw recovery.
A saved render camera projects the rig into the video. Its use throughout an AI
video is an approximation, not measured physical camera calibration.

## Evidence and priors

- `observations-lk.npz`: opening-seeded optical flow lost coverage and drifted
  along thin legs. Preserved as an unsuccessful automatic observation trial.
- `annotations.json` / `observations-probe.npz`: five agent-marked nonzero frames
  (8, 13, 20, 25, 30 at 6 fps), plus the projected opening pose. Occluded points
  are excluded or downweighted. These are assisted annotations, not detector
  validation or known 3D truth.
- `observations-full.npz`: bidirectional native-24-fps optical flow between these
  anchors, with forward/backward and independent-track agreement checks. Some
  intermediate poses have only 13 of 24 accepted limb markers.
- Body color-centroid displacements provide 2D motion cues. Constant root height,
  small body tilt, modest foot lift, and floor penalties are walking priors.
  The source does not observe foot depth or establish physical contacts.

`probe/` passed the six-pose feasibility check. `full/` passed numeric gates but
introduced awkward limbs where observations were missing; it remains unselected.
One bounded follow-up, `full-temporal/`, adds stronger temporal regularization and
weak interpolation priors from the reviewed poses, especially on missing chains.
Interpolated poses are priors, never counted as observations. Executed solver
snapshots and protocol hashes are retained for all three fits.

## Results and their limits

Selected fit-data projection p95 is 10.70 pixels versus baseline 224.39 pixels
at 1440 resolution. Maximum native-pose body tilt is 1.01 degrees, foot joint
height spans -0.0012 to 0.0651 in normalized rig coordinates. These improve the
previous exaggerated lifts and downward drift but partly reflect imposed priors.

A separate agent foot-tip audit at non-anchor frames 16 and 23 has median error
40.52 pixels versus baseline 62.49, and p95 80.33 versus 133.06 (15 visible tips).
See `nonanchor-foot-audit.json`. Annotation uncertainty is approximately 20 pixels;
these frames already had partial automatic observations during fitting. This is
an additional manual audit, not an unseen-video test. The remaining error shows
that the low fitting score does not establish accurate distal motion.

## Actual skeletal delivery

`result/spider-walk.glb` contains one five-second bone animation, one skin,
43 bones and zero morph targets. `result/spider-walk.blend` is editable.
The side-by-side MP4/GIF shows the AI source and actual reimported GLB, with an
x-ray overlay of its driving skeleton. Unobscured playback is also saved.

- Blender reimport: 601 samples at 120 fps, max vertex discrepancy 6.78e-5.
- Godot imported transforms and skin evaluation: 601 samples at 120 fps,
  max discrepancy 7.95e-5. This passes the declared 1e-4 tolerance.
- Render review: all 31 native poses in front/back views and six separate Godot
  OpenGL images inspected. No large surface tear observed; distal poses remain
  imperfect. Numerical evaluation and rendered inspection are separate evidence.
- Exported-curve edge-ratio p01/p99: 0.942/1.049, maximum 1.394; duplicate-position
  seams have zero measured separation. Minimum surface Z is -0.020 against an
  uncalibrated rest-floor convention, so floor clearance is not accepted.
- Endpoint surface displacement p95 is 0.465 of original span, including root
  travel. This is not a seamless loop and GIF repetition should not imply one.

Hash-bound reviews live in `workflow-review.json` and
`result/delivery/visual-review.json`. No shared solver defaults are promoted.

## Workflow learning

Source-constrained fitting can improve an intact skeletal asset without another
neural recovery run. Reliable limb identity and visibility are the remaining
bottleneck: a solver can fit observed knees very well while unobserved feet choose
wrong poses. Review missing-marker coverage and non-anchor distal motion before
extending a fit. Temporal anchor priors help continuity but cannot replace actual
observations, identify physical contacts, or prove generalization.

The subsequent [cropped CoTracker test](spider-cotracker.md) retained only 40% of
checked visible tips, matching LK coverage, so no new skeletal refit ran. Its
rejection audit distinguishes a visible foot from visibility of the originally
queried surface point and motivates a separately evaluated tip-reacquisition test.

The [agent-assisted finishing policy](../agent-assisted-finishing.md) now makes
a bounded correction of the remaining feet the next delivery step, using this
saved candidate. Further tracking research is optional. No additional pose edit
or new animation acceptance occurred in that documentation change.

The [completed agent finishing pass](spider-agent-finish.md) now supplies a separate
candidate: eight corrected poses and one targeted follow-up on the same rig,
with actual Blender/Godot export checks and a source/before/after comparison.
