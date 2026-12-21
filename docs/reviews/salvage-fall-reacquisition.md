# Salvage fall: phase re-detection and short tracking

## Intent and frozen inputs

Novel-motion video reconstruction on the same Salvage deckhand and five-second
fall, ending prone. This follows the [failed single-seed arm test](salvage-fall-arm-chain.md).
Reuse all four generated views, the original 41-sample timing map, existing
conditioned SkinTokens rig and first-frame anatomical proposals. No new source,
rig, weights, generated view, camera fit or motion solve.

The user authorized testing re-detection at later phases and shorter track
intervals. One fixed configuration ran locally: cached grayscale DINOv2 features,
31 CoTracker3 jobs on MPS, and OpenCV validation. Tracking took about 88.7 seconds
summed across jobs, excluding feature extraction and review. No remote inference,
fal, R-DMesh or SkinTokens calls. All services stayed local.

Artifacts: `experiments/out/salvage_fall_reacquire/`.
`protocol.json` records hypothesis, configuration, script/dependency/input hashes
and budget. Per-job `receipt.json` includes checkpoint, video, query and output
hashes. `workflow_review.json` binds the final inspected artifacts to SHA-256.

## Bounded hypothesis

Re-detect regions at generated sample indices **0, 6, 12, 18, 24, 30, 36, 40**:
source times 0, 0.75, 1.5, 2.25, 2.96, 3.71, 4.46 and 4.96 seconds.
Use the earlier semantic reference bank plus accepted first-frame appearances.
Search the whole foreground; do not constrain later candidates to the drifting
track or old pose. Compare hand/elbow/shoulder features against the six existing
region classes, apply a fixed similarity/margin check and spatial suppression,
and retain at most three candidates per class.

These are **coarse feature-based region proposals, not supervised joint
detections**. Neither an elbow label nor a shoulder label establishes an internal
joint center or a connected arm. Side labels are intentionally absent except
for the frozen initial right-hand proposal, itself inferred from the rest camera.
No manual landmark clicks or corrections were used.

Track each phase's candidates backward and forward in a window extending up to
six samples each way: at most 13 samples, about 1.5 seconds. Preserve decoded
pixels with lossless window files. Use the previous visibility/foreground/LK
checks unchanged. Connect adjacent phase hand tracks only through a unique,
reciprocal overlap match with at least three usable samples, excluding both seed
frames. Ambiguous matches cannot propagate side identity.

## Results and regressions

| View | Old right-hand coverage | New coverage linked to initial right seed | Frames with anonymous hand candidates |
| --- | ---: | ---: | ---: |
| +60° | 5/41 | 6/41 | 37/41 |
| +120° | 9/41 | 7/41 | 36/41 |
| +180° | 1/41 | 2/41 | 40/41 |
| +240° | 5/41 | 5/41 | 37/41 |

Counts are unions of locally usable short tracks, not verified anatomical recall.
Anonymous and linked coverage can overlap. The preview selects the nearest seed
phase to avoid overlaying duplicate windows. There are 201 region-track nodes
and 33 accepted adjacent-phase hand links, but **no later phase connects back to
an initial right-hand seed**. Right-hand coverage at landing remains zero in all
four views. The +120° original-identity coverage regresses from 9 to 7 samples.

Re-detection does find visible hands in several landing/prone views where the
old track sat on the back or background. It also produces hand candidates on
boots; in the +180° impact view, proposed hands are on the rear feet while the
visible forward hand is missed. Some shoulder/elbow proposals lie on the neck,
torso, legs or wrong portion of the arm. Multiple proposals can cover one hand.
More tracked foreground points do not establish recovered anatomy.

Frozen affine/recolor controls from the previous rest-render diagnostic expose
the anatomy limitation even without motion:

| Region | Proposals within 28.8 px of a known same-region proxy | Proposal precision |
| --- | ---: | ---: |
| Hand | 8/8 | 100% |
| Elbow | 7/13 | 53.8% |
| Shoulder | 6/15 | 40% |

These are coarse, side-agnostic rest controls, not articulated held-out motions
or ground truth for the generated video. Hand control precision does not excuse
the observed boot false positives in the fall. Shoulder/elbow failures prevent
using this detector as an anatomical chain estimator.

## Visual evidence and decision

Codex inspected both early/late detection sheets and the four-view impact frame.
`comparison.mp4` and `comparison_slow.mp4` show region tracks across all views.
Normal preview: H.264, 1152-square, 120 frames at 24 FPS, five seconds; nearest
original source-index mapping preserves timing without inventing motion.

- Green: connected to the initial right seed, still an inferred side label.
- Amber: hand candidate with unknown side.
- Blue: arm-region candidate, not a joint or connected chain.
- Red: rejected local track. Gray cross: old drifting hand track.

Observed: predictions, local consistency checks, known transformed-render
locations and visible false positives. Inferred: generated imagery, semantic
labels and original right-side assignment. Unknown: correct later left/right
identity, whole arm topology, joint centers and true 3D motion.

**Rejected for reconstruction or animation delivery.** The requested local
experiment is complete. Re-detection is useful for proposing later hand locations,
but the detector and identity links are insufficient. No camera fitting,
triangulation, arm solve, deformation, contact, ending, export or engine approval
followed. Prior rejected motion/skin evidence and unqualified rig status remain
unchanged. No user acceptance or shared-default promotion is inferred.

The next substantive change should address anatomical supervision: an estimator
that distinguishes hands from feet and predicts connected joints with side and
occlusion confidence. Evaluate it on articulated character renders and held-out
poses, including visible hands beside boots, before further tracking/fitting.
Another descriptor threshold adjustment would not establish that capability.

## Reproduction and checks

```sh
.venv/bin/python -m experiments.salvage_fall_reacquire detect
.venv/bin/python -m experiments.salvage_fall_reacquire track
.venv/bin/python -m experiments.salvage_fall_reacquire assemble
.venv/bin/python -m experiments.review_salvage_reacquire
```

Input/output hash validation, query offsets and window lengths, decoded-pixel
identity, link structure, unknown-identity preservation, control failures,
compilation and preview metadata were checked. Results are in `validation.json`.
The scripts remain opt-in experiments; shared pipeline defaults are unchanged.
