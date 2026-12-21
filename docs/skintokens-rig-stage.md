# Improve the rig before asking it to animate

The objective is a usable bind at the end of character preparation. Moving a
repair onto a GPU pod does not make it part of neural inference. Keep the stage
boundary, compute placement, and evidence separate.

For the current animal work, the [rig-calibration stage](skintokens-rig-calibration.md)
explicitly retains the SkinTokens skeleton. Its first dog trial optimizes static
weights across synthetic poses, reserves separate challenges and replays the same
motion fitter. This post-binding experiment improves relative skin metrics but
does not yet optimize pivots/limits or qualify the refitted hop.

## Current implementation versus target workflow

| Stage | Current behavior | Improvement and evidence boundary |
| --- | --- | --- |
| Before inference | Preparation imports/converts and may decimate the source. `--use-skeleton` can request re-skinning an existing skeleton. | Add an explicit input contract: declared rest pose/axes/scale, connected parts and intentional attachments, topology and decimation preservation, source-to-rigging-surface correspondence. Reject ambiguous anatomy rather than silently changing it. A clean proxy used **as inference input** is a future paired test; our seam experiment only changed processing **after** prediction. |
| Neural prediction on GPU | Production calls SkinTokens with `--use_transfer`; ordinary voxel postprocessing is **not enabled**. The deckhand experiment sampled one new 52-joint skeleton and dense bind. | When a trusted skeleton exists, test skeleton-conditioned SkinTokens on the same character. This changes information supplied to prediction. The option exists, but its quality and skeleton preservation have not been validated on this deckhand. Compare against the existing trusted bind and retain the unconditional prediction as context, accounting for the changed skeleton. Do not call the unqualified old source skin trusted. |
| Dense bind, before compression/export | Experimental wrappers retain raw prediction, normalize dense rows, and test topology-aware processing. Production does not retain these intermediate arrays. | Preserve raw arrays and checkpoint/seed/input hashes in the rig job. Run action-independent articulation checks on normalized dense binding; separately report raw, repaired dense and compressed results. A bounded repair is eligible for consideration only if protected-region and independent-pose checks do not regress. Failed output remains diagnostic. |
| Compression and transfer | Production emits at most four influences using upstream transfer. Controlled experiments found wrong seam-copy selection after weights diverged. | Preserve triangle/corner identity and seam coupling, then compare compressed deformation to the dense target. This prevents export from concealing or adding defects. Calibrated compression remains experimental because it regressed one independent bend. |
| After rigging, before motion | Shared `check_character_rig` locally reimports the GLB and runs rig qualification. Unqualified rigs block ordinary motion generation unless explicitly used for diagnosis. | Keep this independent export check even if dense checks also run in the remote rig job. A remote job completing successfully is not a rig passing qualification. |
| After animation | Motion, contact, loop/ending, deformation and actual-export checks. | These remain necessary for each action, but should not be the first opportunity to discover a bad bind. |

The older `SurfaceRigBackend` is unexecuted experimental scaffolding, not the
new default. It processes a surface **after** prediction and selects that result
without the proposed paired dense checks. Do not wire it into production merely
because it has “surface” in its name. No rigging default changes in this trial.

For the next **inference-quality** experiment, prioritize the known-skeleton
condition on this character over more downstream smoothing or new random models.
Pin the prepared mesh and trusted skeleton, confirm the conditioning path actually
receives that skeleton, save one raw prediction, and compare dense articulation
before compression. Check the returned joint/rest transforms rather than trusting
the flag. A changed skeleton invalidates reuse of old per-bone transforms; transfer
the same source action through a declared adapter and retain this limitation.

For an arbitrary new character without a trusted skeleton, template assignment or
joint correction is an additional unvalidated stage. Do not claim that providing
a manual skeleton has solved general automatic rigging. Better input rest pose,
part separation and topology are plausible upstream hypotheses, not proven fixes
from the postprocessing experiments.

## One bounded dense-bind test on the deckhand

The next local test uses the same raw SkinTokens prediction and normalized dense
weights. There are zero new predictions or GPU jobs. It tests one explicit
hypothesis: hold high-dominance weight rows fixed while smoothing uncertain
transitions across the authorized connected rigging surface.

At one shirt edge the raw pelvis influence falls from 53% to 2.4%, while clavicle
influence rises from 46% to 92%. Such discontinuities exist before compression.
They motivate testing a surface prior, but do not prove which assignment is right.

`experiments/anchored_surface_bind.py` solves a screened harmonic system with
positive inverse-edge-length conductance, fixed prediction prior strength 0.1,
and fixed anchors wherever an original influence is at least 0.95. On the 5,132
surface vertices, 2,340 are anchors and 2,792 are free. Each anchor keeps its entire
original row. The solve uses no source action, pose calibration, semantic labels,
regional masks, or character-specific spatial cutoffs. Its output is nonnegative,
normalized and identical across each authorized seam group. Prediction dominance
is only a heuristic; it is **not calibrated anatomical confidence**.

This differs from the rejected goat diffusion by fixing dominant rows and solving
the screened system exactly. It still tests a smoothness prior, so the earlier
failure remains relevant. One policy was frozen before evaluation; no sweep or
selective per-body-part patch followed the results. The largest individual weight
change is 0.543, so it cannot be described as a uniformly small edit.

All figures below are peak edge-length strain, not percentages of the mesh damaged.

| Binding | Run whole | Run left boot | Run right boot | Run arms | Independent poses whole |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original dense | 311.58% | 108.00% | 114.06% | 92.36% | 154.65% |
| Anchored dense | 145.73% | 84.20% | 88.31% | 93.29% | 80.88% |
| Original top four | 398.50% | 398.50% | 113.81% | 92.35% | 155.85% |
| Anchored top four | 189.05% | 88.61% | 94.22% | 189.05% | 129.61% |

Dense crotch peak improves from 100.19% to 89.09%, but still fails. Dense arms'
run p95 edge peak worsens from 23.57% to 29.60%; independent arm p95 also worsens.
After ordinary top-four compression, arm peak is much worse. Thus both new
candidates fail the frozen non-regression rule. All 3,299 tested seam groups remain
coupled. Continuity alone again cannot approve deformation.

Regions and all 21 independent poses are unchanged from the earlier experiment.
They are geometric masks, not certified segmentation: in particular the frozen
“head” height mask includes some high arm vertices. This limitation is preserved
rather than changing evaluation regions to improve the result.

The conclusion is **a useful diagnostic improvement, not a production repair**.
No anatomy, source action, cadence, floor, or motion transforms were changed.
The default processor is unchanged. Tests cover fixed anchors, normalization,
scale invariance, seam copies, close disconnected shells, conflicting groups,
and components without anchors. The full suite passes 148 tests.

Artifacts are in `experiments/out/salvage_dense_bind/`: `protocol.json`,
`solve.json`, `evaluation.json`, raw/anchored dense/four-weight pose caches,
`anchored_top4/animation/retained_mesh/animated.glb`, `export_report.json`, and
`comparison.mp4`. The actual exported GLB is reimported and rendered with the
same two cameras as the baseline. See `completion.json` for hash-bound review,
roundtrip evidence and limitations. No engine or subframe validation is claimed.

Reproduce with:

```sh
.venv/bin/python -m experiments.exp_salvage_dense_bind
.venv/bin/python -m experiments.export_salvage_dense_bind
.venv/bin/python -m experiments.review_salvage_dense_bind
.venv/bin/python -m pytest -q
```

## Supplied-skeleton test now executed

The conditioning experiment proposed above is now [complete on the deckhand](salvage-skintokens-conditioned.md).
The actual generation call receives the supplied skeleton and preserves its decoded
prefix. However, tokenization shifts the original joints, transfer fails on an
armature-name lookup, dense regional regressions remain, and top-four compression
introduces major crotch damage. Local recovery preserves the single saved prediction.
Thus the option is now exercised, but a production-quality conditioned rig is still
unvalidated. Prioritize dense/compression qualification and robust correspondence
before treating this as the default rigging route. The table above describes the
pre-trial implementation boundary; its previously unexecuted conditioning proposal
should now be read with this result.

The subsequent [conditioned compression trial](salvage-conditioned-compression.md)
improves four-weight run/probe maxima to 445.49%/257.11% but remains substantially
worse than dense and fails local non-regression. The separate
[startup improvement](skintokens-startup.md) removes an unnecessary model import
from Blender service startup. A live stopped-pod service test reached readiness
in 201.31 seconds with no new prediction. The subsequent character-load RPC passes,
but export hits the existing armature-name bug. Full-inference timing remains
unmeasured; the adapter stays opt-in. These are separate quality and operational
workstreams.

The next [export repair](skintokens-export-repair.md) resolves the object-name
blocker and the hard-coded vertex-clear range. Native and retained-mesh RPC
roundtrips now preserve the saved character's geometry, joints and weights within
float tolerance; retained texture pixels match exactly. The repaired fast service
is enabled locally, with a shared launcher for regular and conditioned jobs.
The transfer routine's nearest-position correspondence and animation deformation
remain separate, unqualified stages. No prediction or motion fit was repeated.
