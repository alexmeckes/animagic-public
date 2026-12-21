# Image-estimated heading on the combined dog control

2026-09-18. **The image tracker restores the missing turn on this controlled
case.** Ending heading is 149.40° against 150° truth; mean absolute heading error
is 0.46°, maximum 2.38°. This follows the
[rotation control](dog-actionmesh-rotation-control.md). It does not repair or
explain the severe tearing in the earlier AI turning hop.

## One bounded experiment

The tracker receives the 31 combined-motion RGBA frames at 6 fps and the original
static textured dog. It never opens the known yaw, source camera, motion truth,
separate articulation-only clip or previous oracle. Estimates are frozen and
hashed before a separate evaluator opens the truth. Initial registration already
aligns the recovered opening surface with the original static mesh; no later
truth-based rotation is fitted.

The declared assumptions are a fixed orthographic camera and upright rotation
about the model's +Z axis. A coarse static template bank searches the entire
heading circle in 10° increments and camera elevation from −10° to 40° in 10°
increments. Only the opening image selects elevation: 10°, versus 10.20° in the
withheld camera record. A second full-circle bank at 2° spacing supplies the
per-frame heading candidates. There are 396 template renders, one calibration
and one tracking pass; no parameter sweep follows evaluation.

Templates use the original model, materials and existing Blender lighting setup.
Alpha-bounded crops preserve aspect ratio and discard translation/scale. The
image cost combines silhouette (65%) and premultiplied color (35%), with the lower
30% of each normalized image weighted by half because feet articulate. Circular
dynamic programming weakly favors temporal continuity; quadratic interpolation
and a weak second-difference penalty remove grid steps. No target turn, direction
or timing schedule is supplied. Cost gaps are diagnostics, not calibrated
confidence probabilities.

The candidate uses **the combined clip's own ActionMesh recovery**. Its small
existing torso yaw is estimated from a fixed opening torso patch and replaced
with image-estimated relative yaw. Residual pitch/roll and all within-frame
distances remain unchanged. Rotation uses an inferred opening torso-centroid
pivot, not the known pelvis trajectory. Root travel and ground contacts remain
uncalibrated. The diagnostic has no new skeleton, skinning or game export.

## Measurements and remaining problems

| Measurement | Original recovery | Tracked-heading candidate |
| --- | ---: | ---: |
| Ending torso orientation error | 151.10° | 0.79° |
| Ending centered nearest-vertex p95 error / body height | 33.07% | 7.41% |
| Mean per-frame centered nearest-vertex p95 error / body height | 20.10% | 7.18% |

Heading error and full torso orientation error differ because the latter retains
the original pitch/roll. Surface distances are symmetric nearest-vertex
approximations after translation removal, not exact continuous-surface distances
or correspondence, anatomy, or contact scores.

Angular velocity error against truth has RMS 2.89°/s. The largest estimated step
across a true static-heading interval is 0.91° at the end of the turn; a small
heading wobble remains. Acceleration error RMS is 23.48°/s². Native sampling is
6 fps; no claim of smooth engine interpolation follows from this preview.

Maximum edge-length change from the rotation operation is 1.2e−16 model units;
inverse composition recovers the baseline to 1.7e−16. Local paws, tail and shape
drift are therefore preserved exactly, including their existing defects. The
worst frame still has 0.068% of edges stretched more than twice their initial
length. This is a heading correction, not a deformation repair.

Agent review examined all 31 baseline and candidate poses in both opposing views.
The candidate turns in the source direction and phase without introducing visible
tearing. Existing foot position/shape drift and tail/shape mismatch remain. This
was ordered native-pose inspection, not real-time or engine playback; the packaged
31-frame MP4 also passes a full decode. The candidate is retained as a heading
diagnostic, with no user acceptance or game-quality qualification inferred.

This is an optimistic same-model/material/renderer test with exact alpha. It
does not establish robustness to AI appearance changes, imperfect masks, moving
cameras, pitch/roll, different animals, or occlusion. No solver defaults are
promoted. The original AI hop remains rejected before rig fitting.

## Artifacts and reproduction

Directory: `experiments/out/dog_actionmesh_heading_tracker/`.

- `protocol.json`: predeclared search, assumptions and immutable input hashes.
- `coarse/`, `fine/`, `calibration.json`, `image-costs.npy`: template evidence.
- `heading.json`, `composition.json`, `candidate.npz`: frozen inference and
  combined-recovery composition; no truth or separate no-turn inputs.
- `measurements.json`: truth opened only after freezing those artifacts.
- `heading-comparison.gif` / `.mp4`: rendered input, baseline recovery and the
  same recovery with tracked heading. Blue outputs are surfaces, not rigs.
- Opposing-view all-pose review sheets, `workflow-review.json` and
  `validation.json`: exact review scope, hashes and unchecked capabilities.

Scripts, in execution order: `dog_heading_tracker.py prepare`,
`render_dog_heading_templates.py -- coarse` in Blender,
`dog_heading_tracker.py calibrate`, template renderer `-- fine`, tracker `track`,
`evaluate_dog_heading_tracker.py`, `render_dog_heading_result.py` in Blender,
and `package_dog_heading_result.py`. Inference stages refuse to recreate their
output folders; preserve this evidence before making another candidate.

All work was local. No new AI video, ActionMesh inference, SkinTokens inference
or cloud GPU session ran. The TypeSafe skill's separation of numerical checks
from semantic judgments applies: this tracker is deterministic geometry/image
code and makes no TypeSafe API calls.

## Workflow consequence

Keep image-relative heading as an explicit branch beside local motion recovery:
estimate it from source evidence, compare against recovered heading, compose only
when the upright/fixed-camera assumptions are supported, then recheck motion and
local deformation separately. This experiment demonstrates that separation on
one control; it is not yet a shared production stage.

The next useful test is the existing AI hop's images, with the estimator frozen,
to expose appearance/mask ambiguity before buying another GPU run. Any good
heading estimate there would still leave its torn raw surface rejected. Reusing
that failed case should diagnose the remaining local reconstruction failure,
not promote a rotated broken mesh to a deliverable.

**Follow-up completed:** the [frozen estimator on that AI hop](dog-ai-hop-heading.md)
fails during the articulated turn, selecting rear views where the source shows
the front. The control regression remains exact. Static-pose template matching
is therefore not promoted; the failed case is retained for pose-aware heading
and explicit no-match handling.
