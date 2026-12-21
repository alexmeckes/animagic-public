# Salvage finite local contact: control passes, saved walk rejected

The finite-triangle correction fixes the preceding extended-plane failure on the
known control: it preserves clear motion exactly and recovers an incorrect start
with no audited arm/body crossings and 0.28 px held-out near-hand error. Applying
the identical settings to the saved walk still fails contact and visibility.
Retain the control success and walk failure separately. No defaults are promoted.

## Method and provenance

This is local post-inference arm fitting on the same Salvage character, existing
SkinTokens rig and accepted crotch weight patch. No new GPU, fal, video generation,
rigging or skin fitting ran. The controls use the saved exact synthetic trajectory;
the walk uses `salvage_walk_reattach_arms/candidate.npz` and the original AI-video
hand observations. Non-arm joint transforms and shoulder heads are fixed. Actual
posed body triangles are recomputed with the full skin, including arm influence
on mixed-weight boundary vertices.

[Control protocol](../../experiments/out/salvage_arm_local_contact/protocol.json)
and [walk protocol](../../experiments/out/salvage_walk_local_contact/protocol.json)
pin the inputs, method and budgets. There are two 500-step control fits and one
500-step saved-walk fit, all Adam at .02. The walk uses exactly the control's loss
weights and contact scale; no sweep or retry was performed.

For each currently intersecting pair, the new kernel projects both **finite**
triangles onto face normals, edge-cross axes and in-plane edge normals. A separating
axis gives zero overlap. Otherwise, a piecewise differentiable local separation
depth supplies the corrective penalty. Shared zero-width coplanar axes are ignored;
degenerate all-point/line cases return zero, so the independent mesh gate remains
necessary. This is a corrective surrogate for surfaces, not a solid-volume model.

All three vertices of each participating triangle contribute. Actual crossing
pairs are rebuilt every 20 steps and old contacts are released. Current axes are
recomputed during optimization. Contact depth is normalized by .003 rig units,
with the pinned 8×mean-square + 2×maximum-square weighting. The existing source,
minimum-change and smoothness terms stay fixed. No preferred hanging-arm pose or
hidden-arm target is introduced. The normalization and contact lifecycle change
with the geometric kernel; this is not a one-component causal ablation.

At step 0 and every 20 steps through 500, an independent Blender oracle checks
253 local-SLERP/FK samples. Both upper-arm and forearm/hand regions must have zero
crossings and fitting observations must remain visible before a checkpoint is
eligible. Eligible candidates are ranked using fitting observations and minimum
change; held-out image coordinates and known 3D errors do not select a checkpoint.
The oracle reuses cached results only when both motion arrays are byte-identical.

## Geometry precheck

[Preflight](../../experiments/out/salvage_arm_local_contact/preflight.json) verifies
crossing, spatially separated, parallel and coplanar fixtures, a descending gradient
step, pair symmetry and rigid-transform invariance. All assertions pass.

The same 2,617 triangle pairs from the original incorrect control have positive
depth in that incorrect pose, and **all have zero depth in the known clear pose**.
The previous extended-plane method rejected 491 of those clear-pose pair
constraints. Truth is used for this objective check and the declared correct-start
control only; it is never a target for the incorrect-start fit.

## Known-motion results

[Control metrics](../../experiments/out/salvage_arm_local_contact/metrics.json)
and [separate saved-motion audit](../../experiments/out/salvage_arm_local_contact/triangle-audit.json):

| Variant | Excluded near error | Near / far mean rotation error | Near / far forearm crossing times, of 253 |
| --- | ---: | ---: | ---: |
| Incorrect initializer | 52.03 px | 15.83° / 14.05° | 85 / 253 |
| Original visible-contact fitter | 2.79 px | 10.16° / 10.11° | 50 / 0 |
| Extended-plane trial, rejected | 37.21 px | 23.37° / 33.10° | 253 / 126 |
| Finite local contact | **0.28 px** | **5.26° / 8.53°** | **0 / 0** |

The correct-start fit is exactly unchanged, with zero source error and zero
crossings in both arm categories. All 26 checkpoints are eligible and the first
zero-score checkpoint is retained. The incorrect-start fit first clears the
sampled intersection gate at step 60; 23/26 checkpoints are eligible. Step 500 is
selected from those eligible checkpoints using fitting data only.

Both upper-arm and forearm/hand regions are clear at all 253 sampled times. The
near hand stays visible in all 64 keys; held-out error is .276 px mean and .501 px
maximum. Its hand-mask IoU is .908. The far hand is unobserved in this source at
all 64 keys; far pixel error and IoU remain unavailable.

This is a **contact-control pass**, not exact 3D recovery. Near elbow/wrist RMS is
1.035% of rig diagonal and far RMS is 1.415%. Both exceed the previously pinned
1% threshold; mean rotation errors also exceed the 5° threshold. The monocular
centroid evidence still does not establish depth and orientation. Keep these
threshold failures explicit even though the surface contact and image checks pass.

## Saved-walk regression

[Walk metrics](../../experiments/out/salvage_walk_local_contact/metrics.json)
and [triangle audit](../../experiments/out/salvage_walk_local_contact/triangle-audit.json):

| Check | Saved baseline | Local-contact trial |
| --- | ---: | ---: |
| Near forearm/hand crossing times / 253 | 212 | 142 |
| Far forearm/hand crossing times / 253 | 253 | 186 |
| Near upper-arm crossing times / 253 | 244 | 162 |
| Far upper-arm crossing times / 253 | 253 | 191 |
| Near hand visible keys / 64 | 55 | 48 |
| Missing near fit observations / 48 | 8 | 12 |
| Missing near excluded observations / 16 | 1 | 4 |
| Missing far fit observations / 11 | 0 | 2 |
| Common-visible excluded near error, 12 observations | 10.42 px | 13.54 px |
| Common-visible excluded far error, 4 observations | 42.42 px | 39.43 px |

The apparent all-available excluded near error changes from 13.67 to 13.54 px,
but three previously visible observations disappear. Comparing the same visible
observations exposes the fidelity regression. Four near fit observations and two
far fit observations also become newly missing.

There are **zero eligible walk checkpoints out of 26**. The raw final is retained
as `rejected.npz`; no accepted candidate is written. Fewer pair crossings and small
mesh-edge improvements do not waive the remaining intersections or lost coverage.
Head and boot surfaces remain exact at all 253 sampled times. Maximum edge stretch
changes from 2.618× to 2.534×; deformation is not separately approved.

This trial does not isolate a single cause of the walk failure. It starts with
substantial intersections and missing observations, unlike the easier exact-source
control. The local surface penalty does not encode a globally consistent solid
inside/outside state, and fitting only centroids still leaves hidden motion
ambiguous. Those are limitations and possible contributors, not proven explanations
for every failed frame or for the upstream GPU inference.

## Review and delivery

Codex reviewed the control's source and alternate-view phase sheets and the walk's
source/baseline/trial phase sheets on 2026-09-13. The control retains a clear arm
trajectory with some 3D difference from truth. The walk remains visibly intersecting
and loses hand visibility. Normal and slow MP4s are fully decoded; this is sampled
visual inspection plus complete media validation, not live engine playback.
No user acceptance is inferred.

| Stage | Control | Saved walk |
| --- | --- | --- |
| Intent/source/rig for this diagnostic | Accepted with hidden far side explicit | Frozen existing inputs; semantic/camera uncertainty retained |
| Clear-start preservation | Accepted on this case | Protected head/boot checks pass |
| Surface contacts and observed fidelity | Accepted on this control | Rejected |
| Full known 3D recovery | Does not pass pinned thresholds | Unknown truth; not approved |
| Skin/challenge poses, loop and engine | Not checked for acceptance | Not checked for acceptance |

- [Control comparison](../../experiments/out/salvage_arm_local_contact/recovery.mp4)
- [Control source camera](../../experiments/out/salvage_arm_local_contact/source-view.mp4)
- [Rejected walk comparison](../../experiments/out/salvage_walk_local_contact/comparison.mp4)
- [Rejected walk alternate view](../../experiments/out/salvage_walk_local_contact/other-view.mp4)

The exact outputs, reviews, scripts and validations are bound by the
[control hashes](../../experiments/out/salvage_arm_local_contact/review-hashes.json)
and [walk hashes](../../experiments/out/salvage_walk_local_contact/review-hashes.json).
The control is diagnostic only, with accepted contact checks; the walk is rejected.
Neither is an approved animation export or a promoted production solver default.

## Workflow consequence

Keep this finite-overlap kernel, clear-start test and actual-crossing rejection
gate as experimental components. Require a saved-sequence regression after a
synthetic control passes; the control alone did not predict the walk outcome.
Always report visibility coverage alongside common-observation errors.

A useful next changed hypothesis is a feasible arm initialization followed by
updates that preserve clearance, compared against repairing an already intersecting
trajectory. Check inside/outside and observation compatibility before treating local
pair separation as a complete contact solver. Stronger calibrated orientation/depth
evidence remains a separate need. Do not increase this penalty or rerun the GPU
without a distinct hypothesis and saved regression checks.

## Reproduction

Completed experiment protocols refuse overwrite. With new output directories:

```sh
.venv/bin/python -m experiments.check_salvage_local_triangle_contact
.venv/bin/python experiments/salvage_arm_local_contact.py
.venv/bin/python -m experiments.evaluate_salvage_arm_local_contact
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/check_salvage_arm_local_contact.py
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_arm_local_contact.py
.venv/bin/python experiments/review_salvage_arm_local_contact.py
.venv/bin/python experiments/salvage_walk_local_contact.py
.venv/bin/python -m experiments.evaluate_salvage_walk_local_contact
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/check_salvage_walk_local_contact.py
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_walk_local_contact.py
.venv/bin/python experiments/review_salvage_walk_local_contact.py
.venv/bin/python -m experiments.finalize_salvage_local_contact
```
