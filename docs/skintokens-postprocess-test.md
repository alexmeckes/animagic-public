# SkinTokens: paired postprocessing and transfer test

**Postprocessing is not safe to enable by default on this goat.** It almost fixes
one front limb and improves the hind limbs, but worsens the other front limb and
introduces inconsistent weights across coincident vertices. The original leakage
also exists before transfer, so transfer is not its sole source.

## Controlled setup

One new prediction was made from the exact decimated goat input used previously
(source SHA-256 `5d429712ea316d2690e3d9db0d74b32364a53541179613d8a96607fcb893d600`).
The previous run's pre-transfer prediction was unavailable. Seed: `20260910`.
The raw predicted asset, dense weights, skeleton, geometry and parent hierarchy
were saved before postprocessing or export. Four exports came from that one saved
prediction:

| Variant | Voxel postprocessing | Transfer to original asset |
| --- | --- | --- |
| raw_native | Off | Off |
| raw_transfer | Off | On |
| post_native | On | Off |
| post_transfer | On | On |

The postprocessing operation matches the upstream `demo.py`: voxel resolution
196, `voxel_skin(..., mode="square")`, multiply the predicted weights, then
normalize. Every export uses four influences per vertex. Each variant receives a
deep copy, preventing an export from changing the next variant's input.

The saved raw/post arrays confirm **identical vertices, faces, joints and
parents**. Only weights change. Upstream revision:
`273b691d35989d71cd17ff2895fdc735097b92d1`, clean checkout. Both model checkpoint
hashes, package versions, generation parameters and artifact hashes are preserved
in [the compact result](skintokens-postprocess-results.json).

## Measurements

All four variants fail the unchanged rig-qualification policy. The table below
uses the raw transferred rig's exact distal regions, edges and synthetic poses
for both versions, so altered region selection cannot manufacture an improvement.

| Limb | Other-limb weight, off → on | Peak distal edge strain, off → on |
| --- | --- | --- |
| Front A (`bone_11`) | 15.50% → 0.014% | 266.52% → 0.13% |
| Front B (`bone_16`) | 20.88% → 6.98% | 211.36% → 870.01% |
| Hind A (`bone_25`) | 0.199% → 0.041% | 13.14% → 0.51% |
| Hind B (`bone_30`) | 0.089% → 0% | 12.26% → 1.77% |

The native export shows the same direction of change: Front A falls from 266.52%
to 0.13%, while Front B rises from 211.36% to 337.74%. Peak values are sensitive
to short edges and representation details. They should not be read as the whole
leg stretching by that factor. Two-view inspection also shows surface distortion
in the postprocessed crouch and extension probes.

Native export splits the render mesh into 24,395 vertices; transfer retains 7,977.
Both contain 8,133 triangles and the same 35-bone skeleton, related by scale and
translation (maximum aligned joint error 0.0000367% of target diagonal). Raw
native and raw transfer give essentially identical regional scores. A geometric
nearest-match audit also found identical raw weights at corresponding positions.
Postprocessing is already problematic in native output; transfer does not create
the original cross-leg influence problem.

## Concrete failure inside postprocessing

The saved prediction contains 1,223 groups of exactly coincident positions,
covering 2,624 vertices. Before postprocessing, every group has identical weights
across its copies. Afterward, **670 groups differ by more than one percentage
point**, with maximum disagreement nearly 100 percentage points.

That inconsistency is present in the saved dense postprocessed weights, before
either export route. Coincident copies with different weights can separate when
their influencing bones move. The goat has split render vertices; treating these
copies consistently is a specific repair target. Coincident positions can also
be intentional in other assets, so a general repair must distinguish render
seams from distinct surfaces rather than blindly welding every nearby point.

This result implicates both the learned prediction's leakage and the optional
postprocessor's handling of this mesh. It does not establish that SkinTokens is
generally unsuitable, nor does one new prediction fully explain the original
goat's exact sample.

## Decision and next test

Keep the current rig gate and leave postprocessing disabled by default. No
production settings or character assets were changed. No candidate is approved.

The focused repair tested next was seam-consistent postprocessing: preserve the render
mesh and UVs, operate on an appropriate connected rigging surface, then transfer
consistent weights back to its split copies. The saved prediction makes that
follow-up possible without generating another skeleton. The completed
[seam-aware follow-up](skintokens-seam-test.md) shows passing limb probes with
remaining surface separation; it has not been promoted to production.

## Evidence and reproduction

Local folder: `experiments/out/skintokens_ablation/`.

- `raw_prediction.pt`, `prediction_raw.npz`, `prediction_post.npz`: preserved
  prediction and dense arrays. The pickle is a locally generated experiment
  artifact; do not load untrusted replacement pickles.
- `{raw,post}_{native,transfer}.glb`: all four paired exports.
- `<variant>/quality/report.json` and `pose_sheet.png`: reimported rig checks.
- `evaluation.json`: standard qualification plus fixed-region comparisons.
- `postprocess_comparison.png`: off/on comparison of extension and crouch probes.
- `environment.json`, `checkpoint_hashes.json`, `complete.json`, `pod_final.json`:
  provenance, hashes and lifecycle evidence.

```sh
.venv/bin/python -m experiments.exp_skintokens_ablation
.venv/bin/python -m experiments.evaluate_skintokens_ablation
```

The completed GPU experiment is reused. Local evaluation requires no GPU or new
prediction. The successful run took 523 seconds including startup, checkpoint
hashing and downloads; voxel postprocessing took 27.1 seconds. A short service
startup timeout and a transient upload failure occurred before any prediction;
their logs are retained. There was no quality-based resampling. The existing GPU
pod was stopped and verified `EXITED` after downloading the evidence.
