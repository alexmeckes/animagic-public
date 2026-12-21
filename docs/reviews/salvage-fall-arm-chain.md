# Salvage fall: local hand tracking and connected-arm diagnostic

## Intent, scope and provenance

Novel-motion video reconstruction on the existing Salvage deckhand's five-second
natural/goofy fall, ending prone. The user authorized a local temporal/arm-chain
test after the [anatomical preflight](salvage-fall-anatomical-preflight.md) failed
complete-arm coverage. This is an explicitly authorized diagnostic exception to
that experiment's stopping point; it does not revoke its rejection or promote
its region seeds to exact mesh observations.

Reuse the saved four SV4D videos, their original 41-frame source-time mapping,
conditioned SkinTokens rig/weights, and rejected single-view fall motion.
No source, rig, skin, camera-orbit or generated-video regeneration.
Four local CoTracker3 calls ran on MPS (about 2–2.5 seconds each), followed by
OpenCV checks, CPU triangulation and analytical arm inference. No new RunPod
inference, fal, R-DMesh or SkinTokens calls.

All artifacts are under `experiments/out/salvage_fall_arm_chain/`:

- `protocol.json`: frozen hypothesis, input/checkpoint/script hashes, thresholds,
  budget, assumptions and diagnostic authorization.
- `v*/{queries.npy,tracks.npz,tracking.json,track_audit.npz}`: exact queries,
  raw tracks, run receipts and rejection masks. Preserve raw occluded predictions.
- `cameras.json`, `candidate.npz`, `report.json`, `validation.json`: cameras,
  candidate geometry, frame-level failures and geometry/negative controls.
- `comparison.mp4`, `comparison_slow.mp4`, `preview.json`: four-view normal/slow
  previews and exact source-frame mapping. Normal preview is H.264, 1152-square,
  120 frames at 24 FPS, five seconds. Sparse generated frames are held by nearest
  original source index; no generated-container 10-FPS timing is assumed.
- `early_sheet.jpg`, `landing_sheet.jpg`, `frame_*.jpg`: inspected still evidence.
- `workflow_review.json`: final hash-bound review and acceptance limits.

## One bounded hypothesis

Track each proposed far-hand region through all 41 generated frames. Use tracker
visibility, foreground inclusion, adjacent-frame Lucas–Kanade forward/backward
agreement and cycle checks to reject unreliable observations. These checks do
not establish anatomy or true visibility by themselves.

Use fixed requested cameras, adjusted only by first-frame silhouette bounding-box
scale/translation, to triangulate the surviving hand observations. Diagnose
cross-view disagreement by reprojection and leave-one-view-out prediction.
Do not refit cameras to force the hand observations to agree.

With at least two locally usable views, infer a connected far arm using the
previous motion's fixed shoulder, exact rig shoulder–elbow and elbow–wrist
distances, and a hand-region extension assumed collinear with the forearm.
The extension comes from the rest hand's weighted surface centroid; it is not
the anatomical wrist or an exact tracked surface point. The elbow bend direction
uses the old elbow as a prior. A ring of alternative elbow positions shows the
remaining ambiguity. Other bones retain the rejected baseline for context.

This estimates one far arm only. It cannot qualify the body, shoulder placement,
wrist articulation, skin or full animation. No generated GLB or BVH is exported.

## Results

| Requested view | Tracker-visible samples | Samples surviving local checks |
| --- | ---: | ---: |
| +60° | 5/41 | 5/41 |
| +120° | 11/41 | 9/41 |
| +180° | 1/41 | 1/41 |
| +240° | 11/41 | 5/41 |

- At least two usable views: **5/41 samples**, all in the first 0.5 seconds.
- All numerical diagnostic checks: **2/41 samples**, at 0.125 and 0.375 seconds.
- No multiview arm estimate at reaching, landing or the prone finish.
- In-sample triangulation error over usable observations in solvable frames:
  median **12.29 px**, p95 **37.89 px**, maximum **46.51 px**.
- Leave-one-view-out error: median **39.42 px**, maximum **74.31 px**.
- No reach clamping was needed in the five solvable samples. This does not make
  their inferred elbow positions anatomically correct.

The numerical checks require maximum in-sample error ≤28.8 px, at least three
views with maximum held-out error ≤43.2 px, adequate ray separation, positive
camera depth and reach correction ≤4% of rig diagonal. No thresholds were tuned
after observing the results. The two passing samples are not visual acceptance.

Known-point projection/triangulation error was below 4e-16 world units; the arm
length errors were below 6e-17. A deliberately offset view failed the held-out
check. Missing landing evidence remains missing and cannot pass the diagnostic.
These validate geometry and rejection logic, not generated correspondence.

## Visual review and interpretation

Codex inspected all four views in the early and landing contact sheets and
the saved frame-zero grid. The preview uses gray for the rejected prior skeleton,
orange for the inferred arm and elbow alternatives, green/red for locally usable
or rejected tracks, and pink crosses for raw triangulated hand locations.
The orange arm disappears when fewer than two usable tracks remain.

The initial coarse hand proposals are plausible in 2D but do not agree as one
3D point under the assumed cameras. The inferred early elbow can lie outside the
rendered arm. Camera error, altered generated proportions, differing surface
points and shoulder/pole priors are confounded; this test does not isolate them.

As the arms lower, hand tracks lose visibility or drift. Later red markers sit
on the back/upper arm or background, including when a hand is visible elsewhere.
The original seed is not reliably reacquired for landing. Foreground inclusion
and small optical-flow cycle error alone would accept some torso drift; retaining
the tracker's visibility rejection prevents that false evidence from entering
triangulation. This is a point-identity failure, not evidence that every later
hand is truly hidden.

Observed evidence: raw tracker predictions, masks, saved images, known-projection
controls. Inferred: anatomical side, generated views, cameras, baseline shoulder,
hand-region approximation and elbow pole. Unknown: correct full 3D arm motion,
internal joint centers, true hidden-hand identity and calibrated camera motion.

## Decision and next experiment

**Rejected as a reconstruction input or repaired animation.** The requested
local experiment and preview are complete. Earlier source/rig/motion/skin review
statuses remain unchanged. Deformation, contact, ending, export and engine
qualification were not performed. No user acceptance or generalization is claimed.

The next useful change is anatomical hand/arm detection at multiple action phases,
with explicit reacquisition and left/right checking after visibility gaps.
Track short intervals between those detections, then validate the cameras and
connected chain. Keeping one appearance point alive from frame zero does not
provide the missing arm evidence here. Do not rerun the same GPU reconstruction
with these failed tracks or patch gaps by treating baseline motion as observation.

Reproduce from the repository root:

```sh
.venv/bin/python -m experiments.salvage_fall_arm_chain track
.venv/bin/python -m experiments.salvage_fall_arm_chain solve
.venv/bin/python -m experiments.review_salvage_arm_chain
```

Saved tracks are reused with hash validation. This remains an opt-in experiment;
shared pipeline defaults and the R-DMesh adapter are unchanged.
