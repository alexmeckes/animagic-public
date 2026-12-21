# Salvage fall: continuous pose curves and body support

The continuous-curve trial removes the previous ending dip, improves image
agreement between annotated poses, and brings the belly onto the floor. **Retain
the experiment as useful solver evidence; reject the animation for delivery.**
The pre-fall reaching pose bends backward, floor penetration increases, and
hidden-side motion and the unchanged skin remain unqualified.

## Intent and frozen change

Novel-motion video reconstruction on the same Salvage deckhand and five-second
natural AI fall, with a one-shot prone finish. This is a post-inference CPU fit.
The saved MoCapAnything predictions, conditioned SkinTokens rig, all skin weights,
rest lengths, source frames, original camera and anatomical labels are unchanged.
No GPU inference, rigging, video generation or detector training ran.

The comparison baseline is the rejected [landmark fit](salvage-landmark-fall.md),
copied byte-for-byte. Initialization still uses the original saved minimum-swing
GPU decode. The new output directory is
`experiments/out/salvage_curve_fall/`; earlier experiments remain untouched.

`protocol.json` freezes input and code hashes before either fit. One known-motion
control and one actual fall fit use the same configuration: 400 Adam steps and at
most 120 LBFGS iterations. The actual fit took about 5.1 seconds, excluding
preparation, rendering, export and review. There were no parameter sweeps.

The bounded bundle changes three things:

- Absolute cubic B-spline curves replace independent frame poses and root
  positions. Rotation columns are normalized to proper rotations. Curves do not
  sit on top of a jittery per-frame initializer.
- A recorded front-central overalls patch supplies an inferred belly-contact
  constraint from frame 56. A soft waist-facing prior supports belly-down posture.
- The final three curve controls are tied so pose and root stop smoothly at
  frame 90 and remain constant. That timing follows the reviewed source; the
  solver did **not** discover the ending automatically.

The optimizer also changes from the previous Adam-only fit to Adam plus LBFGS.
This bundle cannot isolate how much benefit came from each component. Shared
pipeline defaults are unchanged.

## Evidence and assumptions

| Region | Observed or known evidence | Inferred or unknown |
| --- | --- | --- |
| Visible limbs/head | Same 88 fit labels across eight native video frames; same uncertainty radii and omitted points | Clothing boundaries and surface proxies approximate anatomy; the nose remains unlabelled at impact. |
| Hidden side | Original hierarchy and saved pose prior | No new far-leg depth or orientation observations. |
| Hands/feet | Previously checked support intervals, unchanged | Floor and material support remain inferred; palm normals are not measured. |
| Torso | Source shows belly-down support after impact; rest geometry and patch vertex identities are known | Nineteen front-central overalls vertices approximate the belly. Waist-facing direction is a prior, not measured 3D orientation. |
| Ending | Reviewed source is settled by frame 90 | Constant pose after frame 90 is explicitly imposed. |
| Camera | Original native-resolution `side_high` render camera | Its applicability throughout generated video remains assumed. Alternate views show the same reconstruction, not additional observations. |

The same 41 labels at frames 8, 38, 60 and 105 remain excluded from optimization.
They were already reviewed in the preceding trial, so this is a development
regression check, not fresh unseen validation or independent 3D truth. Contact
timing was reviewed across the source and is not held out.

## Known-motion control

An exact sequence uses four of the six saved authored poses: arms lowered, left
step, forward reach and prone reach. Quintic-eased SLERP constructs the truth
independently of the fitted B-spline basis. Deterministic smooth rotation and root
perturbations supply the initializer. Exact image projections use the same sparse
point identities and frame mask as the fall. No actual-fall contact semantics are
imposed on this different control sequence.

| Measurement | Perturbed prior | Curve fit |
| --- | ---: | ---: |
| Full-sequence 3D joint mean error, rig units | 0.09487 | 0.03588 |
| Full-sequence 3D joint maximum error, rig units | 0.33014 | 0.15975 |
| Excluded-frame image mean error, pixels | 123.86 | 18.36 |
| Hidden-leg 3D mean error, rig units | 0.03944 | 0.04749 |

Average 3D error improves 62.2%, but hidden-leg error worsens 20.4%. This validates
neither monocular depth recovery nor a natural physical fall. Basis partition,
endpoint constancy/derivative, proper rotations and fixed-length checks pass.

## Actual fall results

| Measurement | Previous landmark fit | Continuous curves + support |
| --- | ---: | ---: |
| Fit-label mean error, native pixels | 7.69 | 13.31 |
| Excluded-frame mean error, native pixels | 81.91 | 44.16 |
| Excluded-frame median error, native pixels | 48.03 | 22.31 |
| Excluded-frame maximum error, native pixels | 276.95 | 140.66 |
| Reaching frame 38 median error, pixels | 46.38 | 97.45 |
| Impact frame 60 median error, pixels | 123.86 | 59.40 |
| Ending frame 105 median error, pixels | 71.02 | 11.62 |
| Maximum full-mesh floor penetration, rig units | 0.00157 | 0.00879 |
| Supported belly mean absolute floor gap, rig units | 0.07405 | 0.00046 |
| Joint acceleration p95, rig units/s² | 18.33 | 7.87 |
| Final-second vertex-speed p95, rig units/s | 1.1976 | 0, imposed hold |

Mean and maximum excluded-frame errors improve **46.1%** and **49.2%**. The frozen
numeric comparison criteria are met, but the source comparison exposes a reaching
regression around 1.58 seconds: the character arches backward while the reference
leans forward. At impact, head facing still differs from the source. The ending
dip is removed. Alternate views retain a spread, uncertain hidden leg.

The model has a rest height of approximately 0.854 rig units; no physical meter
scale is asserted. Worst floor penetration occurs near frame 39. Belly support
does not establish correct foot support. Full-mesh measurements also retain
deformation regressions: near-arm edge-strain p95 rises from 23.51% to 25.82%, and
far-leg p95 rises from 28.69% to 33.49%. All regions, maxima and per-point errors
remain in `metrics.json`; no skin repair was performed.

## Export, subframes and review

The candidate is applied to the original GLB with original materials and weights,
exported, and reimported. Surface export roundtrip maximum error is 6.89e-7 rig
units. The separate correspondence check still fails after glTF seam splitting;
ordered triangle-corner comparison does not waive it.

The fitted curves and reimported GLB are also evaluated at 477 quarter-frame
samples (96 FPS). Integer keys agree within 1.56e-6 rig units. Between keys,
glTF interpolation differs from the continuous curve by up to **0.00435** units.
Full-mesh penetration reaches 0.00882 units in the reimported subframes. Baking
sampled keys is therefore not exact preservation of the original continuous
trajectory. This is an interpolation difference, not evidence of export
corruption. Target-engine playback remains unchecked.

Normal and one-third-speed comparisons contain all 120 frames at 24 and 8 FPS.
Codex agent review, 2026-09-12, inspected source grids, the belly-patch overlay,
skeleton phases, source/previous/new actual-material mesh comparisons, and
orthogonal mesh phases. Video files were fully decoded and timing checked;
continuous playback was not observed.

| Stage | Decision |
| --- | --- |
| Numerical curve/FK checks and surface roundtrip | accepted technically |
| Skeleton/action | needs_review; better ending and impact, incorrect pre-fall reach |
| Surface contacts | rejected for delivery; belly support improves but penetration/slip remain |
| Deformation | needs_review; unqualified binding and regional regressions |
| One-shot ending | accepted for the explicitly imposed settled finish |
| Shared abrupt-acceleration check | passes at exported sample rate |
| Target engine / generalization | not_checked |
| Overall delivery | rejected |

`review.json` binds the decisions to input/output hashes. `summary.json` keeps
`export` empty and the diagnostic GLB in `candidate_export`. No user acceptance is
inferred. The existing GPU route and earlier rejected result retain their status.

## Reproduction and workflow learning

The three scripts are `experiments/salvage_curve_fall.py`,
`experiments/render_salvage_curve_fall.py`, and
`experiments/review_salvage_curve_fall.py`. A fresh output directory runs
`prepare`, `controls`, `fit`, `review`, then the Blender renderer, followed by
`export`, `package` and `audit` in the review script. Preparation and fitting
refuse to overwrite their prior artifacts. Preserve this directory before an
intentional reproduction.

Existing results can be audited without inference or fitting:

```sh
.venv/bin/python experiments/review_salvage_curve_fall.py audit
```

Shared curves help temporal consistency, but smooth wrong motion is still wrong.
Body support must be checked alongside all limb contacts, and an imposed ending
must be labelled separately from automatic ending detection. The next changed
hypothesis needs evidence/constraints for body and head orientation during the
reach, complete foot support/collision coverage, and another independent recovery
case before promotion. Further smoothing of this development case alone would
not resolve missing depth or establish generalization.
