# Front-paw sole support

The front-paw review exposed an incomplete contact model: constraining only the
lowest mesh point allows a paw to balance on an edge while its sole remains tilted.
Some tilt and deformation already exist before cleanup, particularly in flight.

## Current correction

The optional `contact` policy now identifies a bottom patch on terminal paw bones,
excluding near-floor calf/hock skin. During a sustained stance, the patch follows
the common ground plane while retaining its small rest-surface height differences.
The constraint ramps in and out over roughly 0.12 seconds and skips very brief
contacts, allowing toe-off and landing roll. Airborne poses are unchanged.

A first sole-only prototype made the far front paw sit flatter but increased its
extra edge-length deformation from 2.93% to 4.30%. It was rejected. The final version
also penalizes the most distorted 10% of paw edges, so localized stretching or
compression cannot disappear in a whole-paw average.

## Jump comparison

The baseline is the prior hind-paw correction at `e22ac57`, not the original raw
pipeline output. Percentages below are geometric measurements on this cached clip,
not independent ground-truth animation accuracy.

| Paw | Previous extra edge-length deformation (RMS) | Updated |
| --- | ---: | ---: |
| Front, source-camera side | 1.25% | 0.59% |
| Front, opposite side | 2.93% | 2.88% |
| Hind, source-camera side | 1.41% | 1.39% |
| Hind, opposite side | 1.51% | 1.37% |

At sampled landing frame 68, front-sole height spread decreases from 2.64% to
1.22% of body diagonal on the source-camera side, and from 3.21% to 1.96% on the
opposite side (about 54% and 39% reductions). The far front paw's shape improvement
is small; do not describe it as a dramatic deformation fix. All four paws are
measured so a front-paw improvement does not hide a hind-paw regression.

The nine all-paws-airborne frames remain unchanged in shape. Original airborne
deformation is therefore still present. The last half-second of paws is stationary,
but the full-second stop still fails. Worst ground penetration is 0.085% of body
diagonal, compared with 0.009% in the prior candidate; the flatter-contact/shape
tradeoff is not a perfect floor pass. No default promotion is claimed.

## Reproduce and review

From `/path/to/animagic`:

```sh
.venv/bin/python experiments/exp_contact_cleanup.py --out experiments/out/sole_support_guarded
.venv/bin/python experiments/check_sole_support.py --out experiments/out/sole_support_guarded
.venv/bin/python experiments/render_contact_cleanup.py --out experiments/out/sole_support_guarded --baseline experiments/out/paw_deformation_v2/jump/animation.bvh --closeup --focus front
.venv/bin/pytest -q
```

The previous candidate is on the left and the updated version on the right, in
source and opposite views. Close-up cameras follow horizontal travel. The floor
is a review aid, excluded from the asset export. Original meshes, skin weights,
rig, materials, input video/tracks, and eight-second duration are preserved.

[Front-paw comparison](../experiments/out/sole_support_guarded/jump/closeup_front/comparison.mp4)
and [updated GLB](../experiments/out/sole_support_guarded/jump/closeup_front/after_side_high/animated.glb).
[Result bundle](sole-support-results.json) includes all-paw measurements, cached
Walk/Run/biped/exact-track regressions, input and policy hashes, and GLB reimport
checks. The nearly exact reference motion still conflicts with the rest-floor
contract; this remains an optional cleanup policy, not a solved general motion pipeline.

All 43 software tests pass, including brief-contact rejection, smooth release
for toe-off, preservation of held endings, and preservation of airborne poses.
