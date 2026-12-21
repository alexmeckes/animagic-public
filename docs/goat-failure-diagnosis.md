# Goat failure: repair the rig before refitting the motion

The original goat export remains `needs_review`. This investigation reused saved
tracks and motion locally; it generated no new model or video and started no GPU
pod. None of the experimental candidates replaces the original asset.

## Findings

The front-leg deformation already exists in `ik/all_clips.bvh`, before cleanup.
Peak regional edge strain is 441.69% and 196.70% in the two front legs before
cleanup, versus 425.29% and 253.15% afterward. Cleanup trades errors between
regions; it does not remove their cause. The earlier actual GLB roundtrip passed,
so export is not introducing this damage.

The rig has substantial cross-limb influences in its front hoof regions: 82/284
and 224/224 inferred sole vertices have more than 1% weight on another limb.
Maximum cross-limb weight is 20.13% and 29.69%, respectively. The worst front-leg
edges in the pre-cleanup animation lie near the hooves, at rest heights of
0.035–0.059 world units, and their endpoints carry 5.6–20.5% other-limb weight.
This is more than a shoulder-interface concern.

A fixed-motion skinning probe removes other-limb influences below 12% of the
rest diagonal above the floor, tapers removal to zero at 24%, then renormalizes
weights. The animation and all source files stay unchanged. Front-leg peak edge
strain falls from **441.69% to 103.40%** and **196.70% to 109.51%**. Hind-leg
strain and floor penetration barely change. This isolates a major skinning
contribution, but the probe still fails the 25% gate. It is not an approved rig
repair: the height taper is not validated anatomy, and no repaired GLB was
exported or visually accepted. Maximum strain also amplifies errors on short
edges; it should be read alongside the existing visual evidence.

The sampled generated source video lacks the requested clear quarter-turn.
Improving skinning or fitting cannot recover an action absent from the source.

## Tracking-policy ablations

The solver normally retains a 0.3 soft weight for occluded tracks. The old cache
format also represented explicitly rejected background/other-part matches with
zero visibility. These are different kinds of evidence.

Two bounded tests used the same cached inputs and solve settings:

| Policy | Goat floor penetration (% diagonal) | Front-leg peak strain (%) | Fox walk GT error (% diagonal) | Fox run GT error (% diagonal) |
| --- | --- | --- | --- | --- |
| Baseline | 2.138 | 425.29 / 253.15 | 2.089 | 3.925 |
| Exclude every invisible observation | 1.853 | 467.75 / 262.41 | 2.142 | 3.984 |
| Exclude only explicit rejections | 1.865 | 404.41 / 248.69 | 2.124 | 4.065 |

Both policies regress known fox motion. Biped mean error improves, but individual
leg deformation still regresses. The goat ending remains unsettled under both.
Neither policy is accepted as a default repair. GT comparisons use matched
in-place vertices excluding frame zero; they are comparable within this table.

Tracking now persists a separate boolean `observation_mask`. Older masks are
recovered only when raw round query order and scaled coordinates match the merged
cache. The original files are never rewritten. Production and validation consume
these hard exclusions only with `Settings(hard_track_rejections=True)`; the
default is **False**, preserving the previous motion policy. This is experiment
infrastructure, not a claim of improved animation quality. All 62 tests pass.

## Repair sequence

1. **Qualify each rig once.** Detect distal cross-limb weights, repair with
   topology/anatomy-aware regions, and test independent leg lift, deep crouch,
   extension and rear-up poses. Check deformation from both sides and roundtrip
   the repaired exported rig before accepting it. Keep the original rig.
2. **Fit within that rig's valid motion range.** Calibrate bend axes and limits
   from the prepared skeleton and stress tests. Enforce planted-hoof position,
   nonpenetration and skin-deformation constraints during the shared solve.
   Current learned hinge priors and after-the-fact cleanup are insufficient.
3. **Accept source action beats before tracking.** Require a visible rear-up,
   return to support, actual quarter-turn and quiet ending. Missing beats should
   reject the source clip before expensive reconstruction.
4. **Keep the final exported-mesh gate and fidelity regressions.** A fix must
   pass the goat and preserve known fox/biped motion plus raccoon jump/landing.
   Good 2D reprojection alone is not acceptance.

The first implementation target is the reusable rig qualification/repair step.
The probes above identify why to prioritize it; they do not complete that work.

## Evidence and reproduction

- [Compact results](goat-failure-results.json)
- `experiments/out/goat_diagnosis/{before_cleanup,after_cleanup,skin_weight_probe}.json`
- `experiments/out/visibility_repair/{goat,walk,run,biped}/result.json`
- `experiments/out/rejection_mask_repair/{goat,walk,run,biped}/result.json`

```sh
.venv/bin/python -m experiments.exp_goat_rig_diagnosis
.venv/bin/python -m experiments.exp_visibility_repair goat walk run biped --policy all_invisible
.venv/bin/python -m experiments.exp_visibility_repair goat walk run biped --policy rejected_only
.venv/bin/pytest -q
```

Run from `/path/to/animagic`. Completed ablations are cached.
