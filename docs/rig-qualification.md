# Rig qualification before animation

`prepare` now runs a local rig qualification stage. `concept` checks the same
stage before constructing a video provider, requesting video, or invoking GPU
tracking. A failed or unsupported rig stops there. Nothing is automatically
re-rigged or repaired.

## Checks and evidence

- Reimport the actual rigged GLB and compare geometry, skeleton and skin weights
  with `rig_data.npz`. Stale solver data cannot qualify a changed asset.
- Check finite structure, valid hierarchy, normalized weights, unweighted
  vertices, valid face indices, scale and facing direction.
- Infer two or four limb regions from the existing sole/hierarchy analysis.
  Include terminal descendants, even when a toe was missed by sole detection.
- Check other-limb influences in the bottom quarter of each limb region. This
  avoids treating normal shoulder/hip blending as distal weight leakage.
- Run independent 25-degree lift, extension and bend probes for every limb,
  plus combined crouch/extension probes and a quadruped rear-up probe.
- Measure distal edge deformation under full linear blend skinning. Save maxima,
  p95 values, the worst pose/edge, and specific leaking vertex IDs.
- Produce a two-view untextured pose sheet and a BVH of the discrete probes.

Version 2 flags distal other-limb weight above 5%, peak distal or full-limb edge
strain above 25%, and neutral skinning error above 0.001% of world diagonal.
It also measures intended/uncertain attachment separation, with growth above
0.05% of world diagonal requiring review. See the
[surface workflow](surface-workflow.md) for geometric inference, reference-bind
preservation, actual-action results, and remaining limits. These thresholds
are conservative diagnostics, not validated anatomical limits. Very short edges
can dominate maximum strain; the p95 and pose sheet help assess significance.
The probe BVH is a collection of independent poses, not a motion clip whose
transitions, ground contacts or playback boundary should be graded.

Limb assignment, joint semantics and pose axes are inferred. Unsupported anatomy
returns `needs_review`. Passing means passing these probes, not certification for
every action. Self-intersection, full joint-range coverage and anatomical validity
remain outside this stage; the final exported-animation quality gate still runs.

The [seam-aware goat test](skintokens-seam-test.md) exposes a concrete limitation:
a candidate passes every distal limb check while coincident copies at other
surface attachments separate by 4.39% of mesh diagonal. Review full-body surface
continuity as well as limb scores. That candidate was not promoted; intended
surface classification and a continuity gate are now implemented in the
[follow-up](surface-workflow.md). That follow-up also exposed upper-limb
deformation beyond the earlier distal-only scope. Its repaired goat still needs
review and the unseen-model test is pending.

Reports are in `runs/<character>/rig/quality/`. Cache reuse requires matching GLB
and NPZ hashes, policy, facing direction and relevant implementation hashes, with
the expected evidence files present. No source asset is rewritten.

## Commands

```sh
animagic check-rig goat-fresh
animagic check-rig fox --force
animagic prepare <name> <mesh.glb> --redo rig_quality
```

`prepare` and `check-rig` return exit code 2 for `needs_review` after saving the
evidence. Regular `concept` stops before paid work when qualification fails.
For deliberate diagnostic experiments, `concept --allow-unqualified-rig` records
the exception. It never changes the rig report to passed and cannot promote that
concept's candidate export to an approved export, even if motion checks pass.
Known-motion `validate` remains a separate diagnostic benchmark path.

## Existing asset check

| Rig | Result |
| --- | --- |
| Original goat | Both front limbs fail leakage and deformation; one hind limb fails deformation |
| Repaired goat | Front limbs pass; one hind limb still fails deformation |
| Fox | Passes these probes |
| Raccoon | Two hind regions need deformation review |
| Biped | Both leg regions need deformation review |

All were evaluated locally with the same policy and an actual GLB reimport.
[Results and input hashes](rig-qualification-results.json) retain the full per-limb
measurements. This comparison supports using the new stage to localize problems;
it does not establish false-positive rates across arbitrary characters.

## What this says about SkinTokens

The goat's retained `rigged.glb` is the output downloaded directly from the
SkinTokens CLI with `--use_transfer`. Re-extracting it gives exactly the same
weights and rest vertices as the prepared `rig_data.npz` (maximum differences
both zero). The bad influences therefore existed by the end of the rigging stage;
our later NPZ extraction did not introduce them.

The [upstream CLI implementation](https://github.com/VAST-AI-Research/SkinTokens/blob/main/demo.py)
predicts an asset, optionally applies voxel-based skin postprocessing, then exports
or transfers weights onto the original asset. Our invocation enables transfer and
does not enable `--use_postprocess`. The upstream option is documented in the
[official README](https://github.com/VAST-AI-Research/SkinTokens#usage).

We did not retain the pre-transfer prediction or the exact upstream revision and
checkpoint hash for this old run. The backend deleted its temporary remote rig
directory after downloading the output. Consequently we cannot attribute the
defect specifically to the predictor, transfer, preprocessing, or an interaction
with this input mesh. Optional postprocessing was subsequently tested in the
controlled experiments linked below and remains disabled by default.

The [paired postprocessing/transfer test](skintokens-postprocess-test.md) retained
one new prediction, its skeleton and dense weights, upstream revision, checkpoint
hashes and generation parameters. The [seam-aware follow-up](skintokens-seam-test.md)
reused that prediction with no resampling. These separate postprocessing and
transfer effects without selecting among randomly regenerated rigs.

## Validation

74 tests pass, including clean independent limb motion, one-vertex leakage,
scale invariance, malformed rigs, changed GLB versus stale solver data, cache
invalidation, CLI failure status, blocking before provider creation, and preventing
diagnostic overrides from producing approved exports. Both sides of the goat's
generated pose sheet were inspected.
