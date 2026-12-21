# Frozen heading tracker on the AI turning hop

2026-09-18. **Rejected: the tracker confuses articulated pose with whole-body
heading.** The successful [controlled test](dog-actionmesh-heading-tracker.md)
does not generalize to this existing AI hop. No new video or GPU recovery ran.

## Fixed experiment

Use the existing 31 BRIA-masked frames at 6 fps, original textured dog and frozen
template-matching settings. Opening-only camera calibration searches the same
216 coarse views and selects elevation 10°, initial yaw 10°. The existing 180-view
fine bank at that elevation is reused. Search spacing, silhouette/color weights,
normalization, circular temporal penalty, quadratic interpolation and smoothing
are unchanged. The adapter reproduces every saved controlled-test heading, cost
and ambiguity gap exactly, with identical selected template indices.

Before inference, source review records the independent head turn, crouch,
flight/turn and held finish. These observations are reserved for review; they
do not constrain the estimator. The source has no calibrated 3D heading truth,
so angular accuracy cannot be reported. One calibration and one tracking pass
ran, with no retuning after failure.

The visualization rotates the **original static mesh in its rest pose** using
estimated yaw. It is an orientation diagnostic, not recovered jump animation,
skeletal transfer or a repaired ActionMesh result. The previously torn surface
remains unchanged and rejected before transfer; this experiment does not compose
the unreliable heading with that surface.

## What failed

Agent review covers all 31 source/heading pairs in ordered frame sheets:

- Frames 2–7: the source head turns toward the camera while its torso stays
  broadly side-on. The tracker introduces varying whole-body rotation.
- Frames 8–15: crouching and takeoff change the silhouette; inferred heading
  reverses instead of remaining consistent with the visible torso.
- **Frames 16–17 (2.67–2.83 s): source chest/front visible, estimated rear view.**
  Selected raw template yaws are −50° and −106°. This is already wrong in the
  image match, before temporal smoothing, unwrapping or any surface composition.
- Frame 18: selection switches to a right-facing view. The smoothed estimate
  changes by 90.42° in one 1/6-second interval. It completes the wrong turn path
  even though its ending direction looks broadly plausible.
- Frames 21–30: the broadly held source finish produces 12.69° estimated heading
  range, with a largest adjacent change of 9.04°.

The continuous final relative angle is −214.28°, equivalent modulo 360° to
+145.72°. Reporting only that wrapped endpoint would hide the incorrect path
through rear-facing views. Neither number is a ground-truth comparison.

Median selected image cost is 0.05101, versus 0.00228 in the controlled clip
(22.4 times larger under the same descriptor). This is mismatch evidence, not
angular error. The alternative-view cost gap remains positive even at the
clearly wrong views: frame 16's gap to candidates at least 30° away is 0.03729.
A confident-looking preference within an inadequate template bank does not
establish correctness. No universal cost or speed rejection threshold is inferred
from this one case.

The observed failure is in heading estimation. Static original-mesh templates
cannot represent independent head turning, the deep crouch, lifted legs, body
pitch and changing AI appearance. The objective chooses incorrect orientations
to accommodate those differences. This does not isolate the contribution of
each descriptor component, prove a particular replacement solver will work, or
explain the original ActionMesh tearing.

## Evidence and limits

Case directory: `experiments/out/dog_ai_hop_heading/`.

- `protocol.json`: fixed settings, pre-inference qualitative observations,
  original input/rejected-recovery and template hashes.
- `frozen-control-tracker.py`, `regression.json`: preserved implementation and
  exact saved-control regression.
- `calibration.json`, `heading.json`, `image-costs.npy`, `measurements.json`,
  `candidate-cost-audit.json`: original predictions, not repaired angles.
- `heading-only/`, `review-*.jpg`: all 31 orientation-only renders and paired
  source/estimate review coverage.
- `ai-hop-heading.mp4` / `.gif`: source at 24 fps, native 6 fps heading held
  between samples, fixed-size tracked source crop. GIF repetition is not a
  seamless game loop. No invented in-between orientation is displayed.
- `workflow-review.json`, `validation.json`: rejection, scoped checks and hashes.

Review is ordered-frame inspection; full MP4 decode is a technical check, not
real-time or engine playback. No skeleton, skin, contact, root trajectory or
export qualification was attempted. No user acceptance is inferred. All original
sources, earlier template banks, the successful control and rejected raw recovery
are preserved. No shared solver defaults changed.

The TypeSafe skill was consulted: geometry and regression checks remain in code,
and no TypeSafe API call was needed. Its live building-guide page was unavailable
through the web tool; the installed skill and saved prior guide remain available.
No TypeSafe integration or API assumptions changed.

## Next bounded hypothesis

Separate torso orientation from articulated head/limb pose. Use anatomically
identified torso evidence and front/back visibility to constrain facing; allow
independent head/limb movement rather than explaining it with a global rotation.
Require an explicit no-reliable-match result when the image cannot be represented.
Evaluate the difficult flight frames and the saved successful control separately.
This is a proposed follow-up, not an implemented correction.

Do not increase smoothing or force a turn schedule to conceal the wrong image
matches. Do not spend another recovery run solely because this heading estimate
has a plausible endpoint. The frozen failed case is now a regression requirement
for any replacement heading method.

The [torso-feature follow-up](dog-torso-heading.md) now tests that rejection
behavior: it withholds the erroneous flight views but leaves the turn unresolved
and regresses on the known control. It does not yet implement a learned anatomical
landmark detector or separate head/limb pose recovery.
