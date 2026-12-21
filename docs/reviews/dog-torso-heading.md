# Torso feature matching with explicit missing observations

2026-09-18. **Incomplete and rejected as a replacement heading method.** The
matcher refuses the AI hop's known wrong-way flight estimates, but supplies only
8 of 31 observations and regresses on the saved control. Its no-match behavior
is useful diagnostic evidence; it does not recover the turn.

## Bounded change

Follow-up to the [failed full-body matcher](dog-ai-hop-heading.md). Reuse the same
original dog, 180 full-circle templates at 2° spacing, opening-estimated camera
elevation, and existing masked control/AI frames. No new video, ActionMesh or
SkinTokens inference runs. Cached SkinTokens weights are used only to select an
approximate model region, not to animate or repair the dog.

Template triangles whose mean pelvis/spine/chest weight exceeds 0.6 become torso
evidence. Other geometry remains present to occlude that region. Six rendered
view checks show that this mostly selects the flank/back/belly, excludes the head,
tail and legs, and misses much of the visible front chest/bib. That coverage gap
was recorded before matching. It is a limitation of the selected region, not
evidence that the binding itself is broken.

SIFT visual features are detected in the torso template regions and matched to
each source image. These are appearance features, **not anatomically identified
chest/hip landmarks or a learned animal pose detector**. Head and limb poses are
excluded from template feature selection; they are not reconstructed separately.
Source-side semantic identity is not guaranteed by template masking. Descriptor
support can also cross region boundaries.

One predeclared test requires mutual descriptor matches, six distinct locations,
geometric inliers spread across the torso, a plausible image similarity transform,
low reprojection residual and torso appearance agreement. Competing distant
headings must not have similar inlier support. Multiple SIFT orientations at one
pixel do not count as separate evidence. The complete parameters and code hash
are frozen in `protocol.json` before the matcher runs.

Frames failing these checks carry null heading. There is no smoothing, action
schedule, held last-good estimate, or interpolation across gaps. The same method
runs once on both 31-frame cases; only after estimates are frozen does the control
evaluator open known rotations. No thresholds are tuned after results.

## Results

| Case / method | Frames with heading | Mean absolute error on those frames | Maximum error |
| --- | ---: | ---: | ---: |
| Previous full-body method, known control | 31 / 31 | 0.46° | 2.38° |
| Torso features, known control | 23 / 31 | 2.17° | 14.00° |
| Torso features, AI hop | 8 / 31 | Unknown | Unknown |

The new control error compares absolute template yaw to known orientation; the
prior tracker reports relative yaw after its opening estimate. The tiny initial
offset is not the material regression: eight missing frames and a 14° error
already prevent replacement. Accepted-only error never waives missing coverage.

The AI observations are frames 2, 3, 22, 23, 25, 26, 27 and 29. The six late
observations all select 148° in template-camera coordinates; this suggests useful
appearance consistency but is not calibrated angular accuracy or a continuous
held ending. Intervening frames remain missing. Frames 16–17, previously assigned
clearly wrong rear views, now return no match. The entire crouch/flight/landing
interval remains unresolved.

Failure diagnostics explain that absence: at AI frame 16 the best template has
only four descriptor matches; at frame 17 no template has more than two geometric
inliers. Even the control's initial frame reaches only five inliers, below the
six-location rule. Templates have a median of 12 torso features, ranging from
zero to 33. Low-texture surfaces, changing pose/appearance and frontal visibility
leave too little repeatable evidence for this implementation.

All 62 source/estimate pairs were inspected as ordered native-frame sheets, with
accepted feature locations overlaid. AI matches mainly follow saddle, belly and
hip boundaries; some touch region/occlusion boundaries. No wrong rear-facing
flight estimate is emitted. That is achieved by withholding the difficult frames,
not by solving them. The control also visibly loses frontal coverage. This is
not a real-time or engine playback review, and no user acceptance is inferred.

## Artifacts and checks

Directory: `experiments/out/dog_torso_heading/`.

- `protocol.json`, `region.json`, `region-review.json`, `torso-region-review.jpg`:
  input hashes, approximate region and its coverage limitations.
- `torso-masks/`: 180 masks aligned with immutable saved RGB templates.
- `control-heading.json`, `ai-heading.json`: sparse observations and explicit
  nulls; per-frame gate decisions do not constitute animation acceptance.
- `*-candidate-audit.json`, `feature-counts.json`, `evaluation.json`: complete
  matching diagnostics and frozen-before-truth control evaluation.
- `torso-heading.mp4` / `.gif`: AI source, old erroneous orientation and new
  orientation-or-gap. Model panels show the static original mesh, not a recovered
  hop, rig or skinned game asset. Source is 24 fps, observations 6 fps.
- `review-*.jpg`, `workflow-review.json`, `validation.json`: exact review coverage,
  artifact hashes, unchanged baseline checks and full MP4 decoding.

Reproduction order: `dog_torso_heading.py prepare`, Blender
`render_dog_torso_masks.py`, `dog_torso_heading.py run`,
`evaluate_dog_torso_heading.py`, `package_dog_torso_heading.py`. Existing output
folders and first predictions are protected against overwriting. No TypeSafe
model call is needed for these numerical checks; the project's existing skill
separation between judgments and code-owned gates remains in force.

The original torn recovery, all prior heading results and the saved successful
control remain unchanged. No surface composition, skeletal fit, export or engine
test follows an incomplete heading track. No shared solver defaults are promoted.

## Next evidence needed

Test actual anatomically identified chest/shoulder/pelvis observations, including
front-chest visibility, before another recovery run. The current skin-weight
selection does not provide those observations. A separate pose model should
explain independent head and limb movement while torso features constrain body
orientation. Preserve missing/occluded landmarks and require the saved control
to retain both coverage and accuracy. Expanding the selected region or relaxing
six-match support alone would not establish correct anatomical correspondence.
