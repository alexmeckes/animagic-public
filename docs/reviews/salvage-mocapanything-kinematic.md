# Deckhand: kinematic fitting of recovered joints

Kinematic fitting reduces mean disagreement with frozen MoCapAnything joint
positions by **69.1%**, preserving the rig's exact bone lengths. It still fails
the visual check: shortened inferred limbs make the fit fold elbows and knees
unnaturally. The saved direction-based initialization looks better through the
fall despite a higher endpoint error. Both remain diagnostic candidates.

## Frozen trial

Novel-motion video reconstruction, continuing the
[precision and adapter repair](salvage-mocapanything-preflight.md). Use the same
conditioned SkinTokens deckhand, the same corrected 64-frame position predictions,
the same camera and five-second timing at 12.8 FPS. Root translation stays fixed.
No new video, learned-model inference, GPU service, rig, skin or donor animation.

Artifacts: `experiments/out/salvage_mocapanything_kinematic/`. The immutable
baseline is `experiments/out/salvage_mocapanything_corrected/converted.npz`.
`protocol.json` freezes input hashes, the hypothesis, budget, settings and numeric
gate. `executed_runner.py` preserves the exact optimizer script used before adding
the saved-initializer export command. `workflow_review.json` binds the inspected
artifacts and decisions to their hashes.

Hypothesis: replacing learned rotations with fixed-length FK fitted to the frozen
positions will remove the rotation-stage distortion. One initialization and one
LBFGS solve, maximum 160 iterations. The numeric gate chosen before fitting was
at least 25% lower mean positional discrepancy, valid rotations and exact bone
lengths; regional regressions and visual action remain separate checks.

Branch joints initialize by aligning rest child directions with recovered child
directions. Single-child joints use minimum swing from the parent's frame.
The optimization fits every joint position with weak initializer and temporal
rotation-acceleration penalties. No anatomical hinge limits or contact constraints
are imposed. Leaf local rotations remain identity: head, hands and toes are not
orientation observations. Twist/reference choices are priors, not recovered truth.

The CPU optimization took 0.26 seconds, excluding imports, initialization, control
checks, export and review. It used 168 objective evaluations including line search.

## Results

All distances below are rig units against **model-inferred positions**, not true
3D motion, measured pixels or contact observations.

| Region | Learned rotations | Position fit |
| --- | ---: | ---: |
| Torso/head | 0.03506 | 0.01179 |
| Left arm | 0.13840 | 0.03821 |
| Right arm | 0.16959 | 0.03965 |
| Left leg | 0.07881 | 0.03302 |
| Right leg | 0.09611 | 0.03674 |
| Whole body mean | 0.09736 | 0.03005 |
| Whole body 95th percentile | 0.23694 | 0.07203 |

Every region and every non-root joint improves in mean target discrepancy; root
error stays zero. Bone-length maximum error is `2.2e-15`, orthogonality maximum
error `5.3e-14`, and the minimum determinant is effectively one. The BVH roundtrip
maximum positional error is `2.16e-6`.

Five independently evaluated synthetic BVH poses, including neutral and a
90-degree root rotation, reconstruct their joint positions below `1.1e-15`.
This checks FK/direction conversion; it does not validate twist, skin deformation
or generalization to noisy video estimates. The control harness initially included
BVH end sites in its comparison, causing a shape mismatch before any fit ran.
Mapping by the 22 rig bone names corrected that harness error.

## Why the lower error is insufficient

In the sampled source view and 60-degree view, the position fit folds arms toward
the head in the initial stance and folds limbs during landing/prone poses. It
cannot simultaneously retain actual lengths and hit the supplied short segments.
`target_length_audit.json` quantifies the conflict:

| Inferred segment | Median length / actual rig length |
| --- | ---: |
| Left shin | 54.3% |
| Right shin | 50.2% |
| Left upper arm | 58.8% |
| Right forearm | 67.7% |

For an edge, the absolute length discrepancy is a lower bound on the sum of its
two endpoint errors. No exact fixed-length reconstruction of these positions
exists. Matching them too closely can introduce unnatural articulation.

That new evidence justified inspecting the **already saved initializer**, without
another optimization or model run. `direction_candidate/` preserves the limb
directions and uses actual rig lengths. Mean target discrepancy is 0.06135—37.0%
below the learned rotations but worse than the optimized 0.03005. It avoids some
of the sharp folding and retains the broad upright/fall/prone sequence. The
initial hidden-side arm direction and limb depth remain questionable; hanging
hands and floor placement are unresolved. Directions alone are not verified 3D
observations or a complete animation solution.

Observed: target length inconsistency, fitting residuals, fixed lengths and
sampled skeleton behavior. Inferred: depth, sides from output channel labels,
minimum twist and leaf orientation. Unknown: true hidden-side motion, anatomical
joint axes/limits, material contacts and world root trajectory.

## Review and delivery

Agent review, 2026-09-12. Both candidates have `comparison_sheet.jpg` at
0, 1.25, 1.875, 2.1875, 3.125 and 4.921875 seconds, with input, frozen positions,
previous rotations, candidate and an oblique view. Normal and half-speed MP4s are
generated; agent visual evidence is the sampled sheets, not target-engine playback.
Pale gray lines show the frozen targets behind the source-view skeletons.

| Stage | Decision |
| --- | --- |
| Frozen-input provenance / synthetic FK control | accepted technically |
| Numeric position-fit gate | accepted technically |
| Optimized whole-body motion | rejected visually |
| Direction initializer | needs_review; not delivery-ready |
| Root travel / contacts / skin / engine | not_checked |
| One-shot ending | needs_review; broad prone phase only |
| BVH export | accepted technically; diagnostic only |

Both source predictions and prior learned-rotation rejection are preserved.
No mesh animation or skin repair follows this unresolved skeleton. No explicit
user acceptance or general workflow promotion is inferred.

The next hypothesis should account for the **character's anatomy and uncertain
depth**: limit elbow/knee bending to validated hinge axes, weight direction and
source-visible evidence separately from unreliable 3D endpoints, and retain
reference-based twist only where it is unobserved. Test on known articulated
renders before treating lower fitting error as an improved animation. No new AI
fall video is needed to test this stage.

## Reproduction

Preserve existing outputs before rerunning the fit.

```sh
.venv/bin/python experiments/salvage_mocapanything_kinematic.py fit
.venv/bin/python experiments/review_salvage_kinematic.py
.venv/bin/python experiments/salvage_mocapanything_kinematic.py directions
.venv/bin/python experiments/review_salvage_kinematic.py --out experiments/out/salvage_mocapanything_kinematic/direction_candidate
```
