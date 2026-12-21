# Shared refinement and second-character evaluation

September 9, 2026. Worktree: `/path/to/animagic`, branch
`codex/recover-motion-baseline`. This continues [hinge-refinement.md](hinge-refinement.md).

## Outcome

Production and validation now use the same refinement/cleanup implementation. Cleanup
reuses hinge axes learned from the first solve, matching production's existing policy;
validation previously relearned them from the second solve. Auxiliary production constraints
are carried through the shared helper. The saved generated-fox production BVH is reproduced
byte for byte. This establishes parity for that case, not universal equivalence of every
production input and validation configuration.

The new biped benchmark **fails motion-quality acceptance**. Refinement changes alternating
feet into feet moving together, and cleanup does not restore the walk. The unseen front
render also reveals raised arms where the native animation has arms down. No global
refinement defaults were tuned to this single character.

## Protocol and repaired assumptions

The local asset `C02_pear_textured_walk.glb` contains a stocky humanoid with 41 bones and the
native clip `preset:biped:walk.001`. It was prepared as `pear`, facing -Y with Z up, preserving
the full mesh, rig and materials. The trial uses four seconds at 24 fps, `side_high`, tracking
texture, cropped CoTracker and reseeding. Tracking ran on the local Apple GPU with the
existing CoTracker source/checkpoint cache. The RunPod remained stopped; no generated-video
or cloud-GPU jobs were submitted. The environment needed `opencv-python-headless` installed.

This asset exposed three invalid assumptions:

1. Preparing a GLB can split seam vertices: source 9,694 became 9,703 prepared vertices.
   Ground-truth evaluation now matches rest positions and skin weights, checking animated
   trajectories for ambiguous coincident matches. Changed geometry/skinning fails explicitly.
2. Exporting and reimporting provisional poses split vertices again, to 9,706. Reseeding
   now projects LBS vertex caches with canonical faces and vertex IDs. The actual cache and
   projection both contain 9,703 vertices, with zero position difference.
3. A native clip can start far from its rest pose. New queries now use actual frame-one
   visibility rather than T-pose visibility. Every initial query in the final trial passes
   that visibility check. Cached tracks retain their original query convention; a changed
   query set invalidates the cached perfect-track score.

The earlier rest-seeded biped experiment remains in the `shared` run folder for provenance.
The accepted measurement protocol is the separate `pose_seed` trial. First-solve BVHs and
gait scores are retained separately to locate regressions between stages.

## Measurements

Vertex errors are percentages of rig bounding-box diagonal; lower is better. Cleanup scores
remove the added root offset when comparing against the native in-place cycle.

| Clip | First solve | Refinement | Cleanup |
|---|---:|---:|---:|
| Fox Walk, cached queries | 2.460% | 2.175% | 2.110% |
| Fox Run, cached queries | 3.947% | 3.944% | 3.944% |
| Biped Walk, actual-frame queries | 5.578% | 6.237% | 6.538% |

The biped's median tracker error is 1.504 pixels, with 81.4% visibility. Its perfect-track
solver error is 4.996%: this measures the current solver with exact 2D tracks, not a
theoretical lower bound on motion recovery. Accurate tracking alone does not resolve pose
ambiguity.

| Biped foot correlation, L_Foot / R_Foot | Value |
|---|---:|
| Native reference | -0.945 |
| First solve | -0.535 |
| Refinement | +0.755 |
| Cleanup | +0.282 |

Negative correlation indicates alternating forward foot positions; positive means moving
together. The first solve only partially recovers the native gait, then refinement reverses
its phase relationship. Cleanup reduces inferred foot slide to 0.0624% diagonal/frame but
still fails the gait criterion. The contact detector's six reported "feet" are near-floor
bone groups including toes/twist bones, not six physical feet.

## Visual and export checks

`experiments/out/shared_validation/pear_review/comparison.mp4` shows native animation,
first solve and final cleanup from the fitted side and unseen front cameras. The reference
is rendered directly from the source animation. Both recovered candidates exhibit raised
arms in the front view; the source view hides much of that error.

Both candidates export all 41 bones, with no unmapped bones, and were reimported and baked
over all 96 frames. Rest-position/skinning correspondence accounts for the extra seam splits.
Maximum position differences from pre-export bakes are 1.057e-6 world units for the first
solve and 7.340e-7 for the final result. These verify the export round trip, not motion quality
or readiness in a game engine. Detail: `pear_review/reimport_checks.json`.

## Reproduction and next slice

Run from the Downloads checkout, using its existing local assets and tracker cache:

```sh
.venv/bin/python -m pytest -q
.venv/bin/python experiments/exp_shared_validation.py fox --tag shared
.venv/bin/python experiments/exp_shared_validation.py pear --tag pose_seed
.venv/bin/python experiments/render_shared_validation.py
```

The evaluator reuses cached renders and tracks. Fresh tracks require the local CoTracker
dependencies and cached checkpoint; `experiments/local_tracker.py` does not download them.
27 tests pass, including shared-policy combinations, correspondence failures and negative
direction arguments. The biped cached replay also reproduces the stage measurements.
Compact evidence and asset hash: [shared-validation-results.json](shared-validation-results.json).
Large local run/preview artifacts remain ignored.

Next, ablate biped refinement reweighting and hinge constraints separately, retaining the
first solve as a candidate and comparing gait, 3D error and unseen-view pose. Keep both fox
clips in the acceptance set: the fox Run is a bound, so globally forcing alternation is
incorrect. Evaluate arm/depth priors separately from the refinement gait failure. A proposed
selection rule must work without ground truth at production time; these native clips are
the test set for evaluating such a rule. The current benchmark failure is recorded, not
hidden by a new heuristic or a lower foot-slide score.
