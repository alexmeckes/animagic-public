# Salvage known arm-motion contact control

The current recovery objective fails an easy, exact-rendered control on this same
character. Starting from the correct clear pose introduces intersections. The
contact loss omits penetrating vertices at the upper-arm/forearm boundary, while
its preferred arm pose rewards moving away from the correct trajectory. Removing
those priors nearly matches the visible hand but does not recover complete 3D
motion. Retain these controls as failures; do not promote the fitter.

## Intent and provenance

This is a synthetic calibration of the local video-reconstruction fitter, supporting
the active Salvage walk repair. It is not a replacement walking animation.
The existing SkinTokens rig and accepted crotch weight patch are reused unchanged
from `experiments/out/salvage_walk_crotch_fit`. All new computation is local CPU
fitting and Blender rendering. No new GPU, fal, video generation or SkinTokens job ran.

The body is fixed at rest. Both arm chains use exactly the previous fitter's four
parameters (swing, abduction, elbow bend, global-Z arm-plane yaw), 17 cubic spline
controls and bounds. The authored truth has modest opposite swing, about 31.5°
abduction and 12.6° elbow bend. It is within this motion family. The known motion
and deterministically perturbed initialization are immutable NPZs. Authoring
parameters are not supplied as 3D targets to the perturbed fits.

There are 64 keys at 12.8 FPS. The same known side camera, mesh, weights and
full-scene depth raster produce exact visible hand centroids. Masks are saved for
evaluation but not fitted. Sixteen near-hand frames (`frame % 4 == 2`) are excluded
from the source loss. The near hand is visible in 64/64 frames; the far hand is
visible in **0/64**. Far source error and IoU are unavailable, not zero-error passes.
The second camera is for review only; it supplies no fitting observations.

## Frozen trial

The [protocol](../../experiments/out/salvage_arm_contact_control/protocol.json)
pins three 500-step Adam fits at learning rate .02, CPU float64, with
visibility/contact correspondences refreshed every 20 steps:

1. Correct initialization with the original full objective.
2. Perturbed initialization with the original full objective.
3. The same perturbed initialization with only the image term, removing all
   contact, action and temporal priors as a diagnostic ablation.

Each full trial freezes its body proxy from its own initializer, matching the
previous solver. No truth body geometry is supplied to the perturbed trials.
A pre-fit clarification and its earlier protocol are retained. No parameter sweep
or additional fit was performed. The source weights, four-DOF model and all full
objective coefficients match the preceding experiment.

The truth passes the independent triangle-crossing audit before any fit:
**zero crossings in both forearm/hand and upper-arm categories at all 253 sampled
times**. This is scoped to the saved arm/body regions. It does not establish whole
scene collision freedom or prove absence of enclosed-volume overlap.

## Results

[Metrics](../../experiments/out/salvage_arm_contact_control/metrics.json) and
[actual triangle audit](../../experiments/out/salvage_arm_contact_control/triangle-audit.json):

| Variant | Excluded near-hand error, px | Near arm mean rotation error | Near elbow/wrist RMS, % rig diagonal | Near distal crossing times / 253 | Far distal crossing times / 253 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Known truth | 0 | 0° | 0 | 0 | 0 |
| Incorrect initialization | 52.03 | 15.83° | 4.02% | 85 | 253 |
| Full objective, correct start | 1.82 | 12.34° | 1.80% | 106 | 0 |
| Full objective, incorrect start | 2.79 | 10.16° | 1.61% | 50 | 0 |
| Image-only, incorrect start | 0.22 | 6.51° | 1.51% | 0 | 253 |

Near-hand mask IoU is .801 for the correct-start full fit, .819 for the
incorrect-start full fit and .909 for image-only recovery. All retain near-hand
visibility. Far rotation errors are respectively 15.22°, 10.11° and 14.05°;
the far arm in the image-only trial stays at its wrong initialization.

The original full objective improves an incorrect start, but neither full fit
passes known-motion recovery or actual contact checks. Image-only also fails the
predeclared 3D thresholds. The far arm cannot be evaluated for source agreement.
A single hand center does not uniquely determine arm depth, elbow configuration
and orientation; small 2D error cannot establish correct 3D recovery.

At the exact truth, source and clearance loss are both **zero**. Total loss is
.36886, of which .36750 comes from the fixed relaxed-arm prior. The full objective
therefore rewards lowering the arms away from this valid pose. Its total decreases
to .17543 while the known near-arm rotation error grows to 12.34°. This identifies
prior conflict on this control, not a universal reason for every past failed video.

### The missed collision is localized

The [contact diagnosis](../../experiments/out/salvage_arm_contact_control/missed-contact-diagnosis.json)
checks the worst key in each full fit (46 and 45). The crossing arm triangles
contain two forearm-dominant vertices and one upper-arm-dominant vertex; they pass
through thigh-weighted overalls. Across the involved faces, only **two of six
vertices** are sampled in the loss. The penetrating boundary vertices, 9072/9074,
are upper-arm dominant and excluded.

For the correct-start fit, the two included points have positive surrogate signed
distances of .00290 and .00215 rig units. The omitted points have distance
−.00224 to the frozen body and −.00226 to the actual posed body. The same omission
appears in the perturbed full fit. This is not solely a subframe problem: crossings
also occur at 27 and 13 of the 64 keys, respectively. Complete surface-region
coverage must include these boundary vertices; sampling only dominant forearm
vertices does not cover every forearm triangle.

Upper-arm crossing counts are recorded separately. The correct-start full fit has
upper-arm crossings at 124/253 near-side times; the incorrect-start full fit at
61/253. The known control has none in either category.

## Validation and visual review

[Subframe validation](../../experiments/out/salvage_arm_contact_control/subframe-validation.json)
checks local-rotation SLERP followed by FK at 253 times. All variants preserve
head and boot surfaces exactly. Bone lengths and rotation orthogonality pass;
mesh edge stretch/compression remains recorded separately, not treated as motion
approval. The known control itself is not a fully qualified skin/deformation asset.

[Render audit](../../experiments/out/salvage_arm_contact_control/render-audit.json)
records 640 newly rendered frames: all five variants, both cameras, 64 keys each.
Blender joint heads match the input to less than 1e-5 rig units. Review videos use
a fixed, identical crop/zoom for the alternate-camera panels only; fitting
coordinates are unchanged. All six normal/slow MP4s fully decode to 64 frames at
12.8/6.4 FPS, recorded in
[media validation](../../experiments/out/salvage_arm_contact_control/media-validation.json).

Codex reviewed phase sheets in both views and the worst correct-start crossing
frame on 2026-09-13. The source view conceals the incorrect arm spacing visible
from the front; the full fits narrow that spacing and introduce clipping. This is
sampled visual inspection plus complete video decode, not live engine playback.
No user acceptance is inferred.

- [Known / incorrect / fitted comparison](../../experiments/out/salvage_arm_contact_control/recovery.mp4)
- [Source-camera comparison](../../experiments/out/salvage_arm_contact_control/source-view.mp4)
- [Correct-start drift and image-only comparison](../../experiments/out/salvage_arm_contact_control/prior-drift.mp4)

## Stage decisions

| Stage | Decision | Evidence / reason |
| --- | --- | --- |
| Intent and rig preflight | accepted for this diagnostic | Exact same mesh/skin, in-family trajectory; not general rig qualification |
| Synthetic source and visibility | accepted for near-hand calibration | Exact camera/labels; near64/64, far0/64 explicitly unavailable |
| Recovered skeleton motion | rejected | All fits fail predeclared known-3D thresholds |
| Surface contact | rejected for full-objective fits | They introduce near-arm crossings from clear truth |
| Deformation / independent challenge poses | not checked for acceptance | Edge ratios retained; no skin repair or separate pose set |
| Loop or ending | not checked | Finite diagnostic clip; no loop seam claim |
| Export / target engine | not checked | No animation export; rendered diagnostic media only |

Reviewer: Codex, 2026-09-13. Decisions apply to the exact artifacts listed in
[review hashes](../../experiments/out/salvage_arm_contact_control/review-hashes.json).
[Summary](../../experiments/out/salvage_arm_contact_control/summary.json):
`status: rejected`, `export: false`; the diagnostic task is complete.

## Workflow consequence and next experiment

First test a contact repair with **complete triangle-region vertex coverage,
including mixed-weight boundaries**, and an actual-crossing rejection gate. Pose
preferences must not make a feasible result collide. Preserve this control and
require the correct-start case to remain clear before testing the saved walk.
Verify the actual triangles at keys/subframes even if the approximate distance
objective passes; denser vertex coverage alone is not a general triangle guarantee.

Then test stronger observed evidence—e.g. calibrated second-view arm features and
orientation-sensitive correspondences—on this same known trajectory. The current
centroid-only side view cannot establish both arms' 3D motion. Independent AI
camera views remain unverified until their geometry/camera consistency is shown.
These are separate changed hypotheses; no new production default is introduced here.

The prior rejected walk remains unchanged. This control validates neither the
upstream learned inference nor a new GPU run, and it does not generalize beyond
one easy static-body trajectory on one character.

## Reproduction

From the repo root, with a new empty output directory (completed fits refuse overwrite):

```sh
.venv/bin/python experiments/salvage_arm_contact_control.py prepare
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/check_salvage_arm_control_triangles.py
.venv/bin/python experiments/salvage_arm_contact_control.py fit
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/check_salvage_arm_control_triangles.py
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_arm_control.py
.venv/bin/python experiments/review_salvage_arm_control.py
.venv/bin/python -m experiments.diagnose_salvage_arm_control_contacts
.venv/bin/python -m experiments.finalize_salvage_arm_control
```

The existing experiment retains the preflight audit and both protocol versions;
the final protocol pins the executed solver hash and clarified body-proxy policy.
