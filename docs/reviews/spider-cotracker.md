# Spider: cropped CoTracker observation trial

The frozen CoTracker3 trial did not improve accepted foot coverage, so the planned
skeletal refit was skipped. The previous assisted GLB remains unchanged. This is
a completed tracking experiment, not a new animation or a qualified walk.

Artifacts: `experiments/out/spider_walk_v2/video-guided/cotracker/`.
Reproduce with `experiments/track_spider_cotracker.py prepare`, `run`, `analyze`;
prepare refuses to overwrite an existing trial. The script's protocol records
source, anchor, checkpoint, query, crop, implementation and evaluation hashes.

## Controlled change

One local Apple MPS CoTracker3 offline call processed all 121 native 24-fps frames
in 13.79 seconds. A moving 810-by-852 crop magnifies the character approximately
1.69 times relative to its full-frame input. The existing five annotated nonzero
poses and camera-projected opening supplied 143 visible knee/ankle/foot queries.
No generation, remote GPU, ActionMesh, SkinTokens, geometry, weight or motion-solver
changes ran. No TypeSafe inference was used; numeric gates and the agent's visual
inspection remain separate.

Corresponding tracks from bracketing anchors must both be marked visible and agree
within 12 source pixels. A projected fixed-bone maximum length plus a 20-pixel
margin rejects impossible segment stretches; it triggered zero rejections. This
is a plausibility filter, not proof of limb identity. Missing anchors stay unknown.

The cached CoTrackerPredictor applies a 0.9 threshold internally and returns
**boolean visibility**, despite the wrapper storing floats. The local >0.5 check
reads those booleans; it is not a threshold on the raw model probabilities.

## Withheld annotation evaluation

Four non-anchor times (frames 10, 16, 23, 28 at 6 fps) contain 30 manually checked
visible foot tips. Frames 16/23 reuse the previous audit; 10/28 were annotated
before inference. These labels were never query seeds or fitting observations.
The corresponding video frames are still input to the tracker, so this tests
label propagation on one clip, not unseen-video generalization. Tip-label
uncertainty is approximately 20 pixels at 1440 resolution.

| Metric | Anchored LK baseline | Cropped CoTracker |
| --- | --- | --- |
| Accepted checked tips | 12/30 (40%) | 12/30 (40%) |
| Accepted median error | 4.29 px | 5.34 px |
| Accepted p95 error | 11.35 px | 10.20 px |
| Shared accepted tips | 8 | 8 |
| Shared median error | 4.29 px | 5.34 px |

The accepted sets differ; their error percentiles alone cannot establish a win.
The predeclared accuracy and common-point regression gates pass. The coverage
gate (at least 65% and a 15-point gain) fails. No thresholds were changed after
seeing these results, and no new tracker sweep or skeletal refit was performed.
All four comparison images were inspected; no obvious identity swap was seen
among accepted feet. Hidden or rejected feet remain unresolved.

## Rejection diagnosis

Among the 18 rejected checked feet, 11 first fail predicted surface-point
visibility, five fail cross-anchor agreement, and two have a missing anchor.
Some visibility failures also disagree between anchors. Rejection categories
are ordered, not independent causes. At 2.67 seconds only one of seven audited
visible tips survives. The saved `tracking-diagnostic.jpg` illustrates this.

Several rejected tracks lie close to the visible tip. For example, both queries
for the folded front-right tip at frame16 are marked hidden but predict locations
about 7–11 pixels from the manual tip. Conversely, the rear-left tip's queries
at that time disagree by 76 pixels, so simply accepting everything would admit
bad evidence. The 12-pixel agreement cutoff also rejects some plausible pairs
within annotation uncertainty. This is diagnostic evidence, not authorization to
retune against these evaluation labels until they pass.

A visible foot and the continued visibility of its originally queried surface
point are different things. The results suggest testing **foot-region tracking
with tip reacquisition**: use reliable knee/ankle tracks and leg identity to locate
an appropriate local image region, then find its currently visible endpoint.
Preserve uncertainty when overlapping legs cannot be separated. A future test
should retain raw visibility probabilities and use fresh held-out labels; it
must separately evaluate recovered coverage and false associations. This is a
proposed follow-up, not an implemented or validated fix.

The result and all reviewed evidence are sealed in `workflow-review.json`.
The earlier `video-guided/result/` animation and its reviews are unchanged.

## Subsequent workflow decision

The user proposed a practical agent finishing pass instead of continued tracking
research. The [adopted finishing policy](../agent-assisted-finishing.md) makes
that the next delivery step for the saved coherent spider candidate. The
reacquisition proposal above remains optional research; this does not change the
failed tracking result or approve the existing animation.
